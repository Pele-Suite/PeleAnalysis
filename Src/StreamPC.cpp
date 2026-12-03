#include <AMReX_Geometry.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Utility.H>
#include <AMReX_MultiFab.H>

#include "StreamPC.H"

using namespace amrex;

typedef Array<Real,AMREX_SPACEDIM> dim3;
typedef Array<int,AMREX_SPACEDIM> int3;

// Particle integer data:
//   idata(0): streamline mode: 0 (unused).
//             pathline mode: the number of valid points on the line; negative once the line has stopped
//   idata(1): direction of integration (+1/-1)
//   idata(2): id of the other line from the same seed

StreamParticleContainer::
StreamParticleContainer(int                                 a_nPtsOnStrm,
                        const Vector<Geometry>            & a_geoms,
                        const Vector<DistributionMapping> & a_dmaps,
                        const Vector<BoxArray>            & a_bas,
                        const Vector<int>                 & a_rrs,
                        const StreamOptions               & a_opts)
  : ParticleContainer<0, 3, 0, 0> (a_geoms, a_dmaps, a_bas, a_rrs),
    opts(a_opts)
{
  AMREX_ALWAYS_ASSERT(opts.nSample >= 0 && opts.nSubSteps >= 1);
  Nlev = a_geoms.size();
  nPtsOnStrm = a_nPtsOnStrm;
  tComp = opts.pathline ? RealData::ncomp : -1;
  sComp = RealData::ncomp + (opts.pathline ? 1 : 0);
  nCompPt = sComp + opts.nSample;
  sizeOfRealStreamData = nPtsOnStrm * nCompPt;
  for (int i=0; i<sizeOfRealStreamData; ++i) {
    AddRealComp(true);
  }
  for (int lev=0; lev<numLevels(); ++lev)
  {
    for (MFIter mfi = MakeMFIter(lev); mfi.isValid(); ++mfi)
    {
      auto& particle_tile = DefineAndReturnParticleTile(lev, mfi.index(), mfi.LocalTileIndex());
    }
  }
  crseFineBA.resize(Nlev);
  for (int lev=0; lev<Nlev-1; ++lev) {
    crseFineBA[lev] = BoxArray(ParticleBoxArray(lev+1)).coarsen(GetParGDB()->refRatio(lev));
  }
}

void
StreamParticleContainer::
InitParticles (const Vector<Vector<Real>>& locs,
               bool bi_directional)
{
  BL_PROFILE("StreamParticleContainer::InitParticles");

  int streamLoc = 0;

  int lev = 0;
  int grid_id = 0;
  int tile_id = 0;
  int owner = ParticleDistributionMap(lev)[0];
  auto& particle_tile = GetParticles(0)[std::make_pair(grid_id,tile_id)];

  if (ParallelDescriptor::MyProc() == owner)
  {
    for (const auto& loc : locs)
    {
      // Keep track of pairs of lines
      Array<Long,2> ppair = {ParticleType::NextID(), ParticleType::NextID()};

      int i_max = bi_directional ? 2 : 1;
      for (int i_part=0; i_part<i_max; i_part++)
      {
        ParticleType p;
        p.id()  = ppair[i_part];
        p.cpu() = ParallelDescriptor::MyProc();

        AMREX_D_EXPR(p.pos(0) = loc[0],
                     p.pos(1) = loc[1],
                     p.pos(2) = loc[2]);

        p.idata(0) = opts.pathline ? 1 : streamLoc; // Valid points (pathline), current position (streamline)
        p.idata(1) = i_part==0 ? +1 : -1;        // Direction of integration
        p.idata(2) = ppair[ i_part==0 ? 1 : 0];  // Other line from this seed

        particle_tile.push_back(p);

        auto& soa = particle_tile.GetStructOfArrays();
        for (int i=0; i<NumRuntimeRealComps(); ++i)
        {
          soa.GetRealData(i).push_back(i<AMREX_SPACEDIM ? loc[i] : 0);
        }
      }
    }
  }
  Redistribute();
}

// Does the particle at x, held on level lev in the box gbx (its valid box grown), need a Redistribute?
bool
StreamParticleContainer::
NeedsMove(const Real* x, int lev, const Box& gbx, const Real* dx, const Real* plo) const
{
  const auto& vse = gbx.smallEnd();
  const auto& vbe = gbx.bigEnd();
  bool move = false;
  for (int d=0; d<AMREX_SPACEDIM; ++d)
  {
    Real blo = plo[d] + vse[d]*dx[d];
    Real bhi = plo[d] + (vbe[d]+1)*dx[d];
    move |= (x[d]<blo || x[d]>bhi);
  }
  if (opts.exact_level && !move && lev < Nlev-1)
  {
    IntVect iv(AMREX_D_DECL(static_cast<int>(std::floor((x[0]-plo[0])/dx[0])),
                            static_cast<int>(std::floor((x[1]-plo[1])/dx[1])),
                            static_cast<int>(std::floor((x[2]-plo[2])/dx[2]))));
    move = crseFineBA[lev].contains(iv);
  }
  return move;
}

void
StreamParticleContainer::
RedistributeIfNeeded(int a_nGrow)
{
  AMREX_ALWAYS_ASSERT(a_nGrow > 0);
  bool redist = false;
  for (int lev = 0; lev < Nlev; ++lev)
  {
    const auto& geom = Geom(lev);
    const auto& dx = geom.CellSize();
    const auto& plo = geom.ProbLo();
    for (MyParIter pti(*this, lev); pti.isValid(); ++pti)
    {
      auto& aos = pti.GetArrayOfStructs();
      // exact_level: keep particles in the valid box, so they move to finer grids as they reach them
      const auto vbx = grow(pti.validbox(), opts.exact_level ? 0 : a_nGrow-1);
      for (int pindex=0; pindex<aos.size(); ++pindex)
      {
        ParticleType& p = aos[pindex];
        if (p.id() > 0)
        {
          dim3 x = {AMREX_D_DECL(p.pos(0), p.pos(1), p.pos(2))};
          redist |= NeedsMove(x.data(), lev, vbx, dx, plo);
        }
      }
    }
  }
  ParallelDescriptor::ReduceBoolOr(redist);
  if (redist) {
    Redistribute();
  }
}

void
StreamParticleContainer::
SetParticleLocation(int a_streamLoc, int a_nGrow)
{
  BL_PROFILE("StreamParticleContainer::SetParticleLocation");

  AMREX_ALWAYS_ASSERT(a_nGrow > 0);
  int offset = nCompPt * a_streamLoc;
  for (int lev = 0; lev < Nlev; ++lev)
  {
    for (MyParIter pti(*this, lev); pti.isValid(); ++pti)
    {
      auto& aos = pti.GetArrayOfStructs();
      auto& soa = pti.GetStructOfArrays();
      for (int pindex=0; pindex<aos.size(); ++pindex)
      {
        ParticleType& p = aos[pindex];
        if (p.id() > 0)
        {
          AMREX_D_EXPR(p.pos(0) = soa.GetRealData(offset + RealData::xloc)[pindex],
                       p.pos(1) = soa.GetRealData(offset + RealData::yloc)[pindex],
                       p.pos(2) = soa.GetRealData(offset + RealData::zloc)[pindex]);
        }
      }
    }
  }
  RedistributeIfNeeded(a_nGrow);
}

static void vnrml(dim3& vec, int dir, bool normalize)
{
  if (!normalize) {
    for (int i=0; i<AMREX_SPACEDIM; ++i) vec[i] *= dir;
    return;
  }
  Real sum = AMREX_D_TERM(vec[0] * vec[0],
                          + vec[1] * vec[1],
                          + vec[2] * vec[2]);
  if (sum > 0) {
    sum = 1. / std::sqrt(sum);
    for (int i=0; i<AMREX_SPACEDIM; ++i) vec[i] *= dir * sum;
  }
  else {
    vec = {AMREX_D_DECL(0, 0, 0)};
  }
}

// Bilinear/trilinear interpolation of components [scomp,scomp+ncomp) of gfab at x into u
static bool ntrp(const dim3& x,const FArrayBox& gfab,int scomp,int ncomp,
                 const Real* dx,const Real* plo,const Real* phi,Real* u)
{
  int3 b;
  dim3 n;

  for (int d=0; d<AMREX_SPACEDIM; ++d) {
    b[d] = std::floor( (x[d] - plo[d]) / dx[d] - 0.5 );
    n[d] = ( x[d] - ( (b[d] + 0.5 ) * dx[d] + plo[d] ) )/dx[d];
    n[d] = std::max(0., std::min(1.,n[d]));
  }

  const auto& gbx = gfab.box();
  const auto& glo = gbx.smallEnd();
  const auto& ghi = gbx.bigEnd();
  for (int d=0; d<AMREX_SPACEDIM; ++d) {
    if (b[d] < glo[d] ||  b[d] > ghi[d]-1) {
      Print() << "dir: " << d << std::endl;
      Print() << "d,b,glo,ghi: " << d << " " << b[d] << " " << glo[d] << " " << ghi[d] << std::endl;
      Print() << "x,plo,phi " << x[d] << " " << plo[d] << " " << phi[d] << std::endl;
      Print() << "boxlo,boxhi " << plo[d]+glo[d]*dx[d] << " " << plo[d]+(ghi[d]+1)*dx[d] << std::endl;
      return false;
    }
  }

  const auto& g = gfab.array();
  for (int c=0; c<ncomp; ++c) {
    const int i = scomp + c;
#if AMREX_SPACEDIM == 2
    u[c] =
      +   n[0]   *   n[1]   * g(b[0]+1,b[1]+1,0,i)
      +   n[0]   * (1-n[1]) * g(b[0]+1,b[1]  ,0,i)
      + (1-n[0]) *   n[1]   * g(b[0]  ,b[1]+1,0,i)
      + (1-n[0]) * (1-n[1]) * g(b[0]  ,b[1]  ,0,i);
#else
    u[c] =
      +    n[0]   *    n[1]  *    n[2]  * g(b[0]+1,b[1]+1,b[2]+1,i)
      +    n[0]   * (1-n[1]) *    n[2]  * g(b[0]+1,b[1]  ,b[2]+1,i)
      +    n[0]   *    n[1]  * (1-n[2]) * g(b[0]+1,b[1]+1,b[2]  ,i)
      +    n[0]   * (1-n[1]) * (1-n[2]) * g(b[0]+1,b[1]  ,b[2]  ,i)
      +  (1-n[0]) *    n[1]  *    n[2]  * g(b[0]  ,b[1]+1,b[2]+1,i)
      +  (1-n[0]) * (1-n[1]) *    n[2]  * g(b[0]  ,b[1]  ,b[2]+1,i)
      +  (1-n[0]) *    n[1]  * (1-n[2]) * g(b[0]  ,b[1]+1,b[2]  ,i)
      +  (1-n[0]) * (1-n[1]) * (1-n[2]) * g(b[0]  ,b[1]  ,b[2]  ,i);
#endif
  }
  return true;
}

static bool ntrpv(const dim3& x,const FArrayBox& gfab,
                  const Real* dx,const Real* plo,const Real* phi,dim3& u)
{
  return ntrp(x,gfab,0,AMREX_SPACEDIM,dx,plo,phi,u.data());
}

// One RK4 step of length dt.  On return, scale (<= 1) is the fraction of the step
// taken; it is below 1 when the step was cut at the domain boundary.
static bool
RK4(dim3 & x,Real dt,const FArrayBox& v,const Real* dx,const Real* plo,const Real* phi,int dir,
    bool normalize, Real& scale)
{
  dim3 vec, k1, k2, k3, k4;
  dim3 xx = x;
  if (!ntrpv(xx,v,dx,plo,phi,vec)) return false;
  vnrml(vec,dir,normalize);

  for (int d=0; d<AMREX_SPACEDIM; ++d) {
    k1[d] = vec[d] * dt;
    xx[d] = x[d] + k1[d] * 0.5;
  }
  if (!ntrpv(xx,v,dx,plo,phi,vec)) return false;
  vnrml(vec,dir,normalize);

  for (int d=0; d<AMREX_SPACEDIM; ++d) {
    k2[d] = vec[d] * dt;
    xx[d] = x[d] + k2[d] * 0.5;
  }
  if (!ntrpv(xx,v,dx,plo,phi,vec)) return false;
  vnrml(vec,dir,normalize);

  for (int d=0; d<AMREX_SPACEDIM; ++d) {
    k3[d] = vec[d] * dt;
    xx[d] = x[d] + k3[d];
  }
  if (!ntrpv(xx,v,dx,plo,phi,vec)) return false;
  vnrml(vec,dir,normalize);

  const Real third = 1./3.;
  const Real sixth = 1./6.;
  dim3 delta;
  for (int d=0; d<AMREX_SPACEDIM; ++d) {
    k4[d] = vec[d] * dt;
    delta[d] = (k1[d] + k4[d])*sixth + (k2[d] + k3[d])*third;
  }

  // cut step length to keep in domain (FIXME: Deal with periodic)
  scale = 1;
  for (int d=0; d<AMREX_SPACEDIM; ++d) {
    if (x[d]+delta[d] < plo[d]) {
      scale = std::min(scale, std::abs((x[d] - plo[d])/delta[d]));
    }
    if (x[d]+delta[d] > phi[d]) {
      scale = std::min(scale, std::abs((phi[d] - x[d])/delta[d]));
    }
  }
  for (int d=0; d<AMREX_SPACEDIM; ++d) {
    x[d] += scale * delta[d];
    x[d] = std::min(phi[d]-1.e-10, std::max(plo[d]+1.e-10, x[d]) ); // Deal with precision issues
  }
  return true;
}

void
StreamParticleContainer::
ComputeNextLocation(int                      a_fromLoc,
                    Real                     a_delta_t,
                    const Vector<MultiFab> & a_vectorField)
{
  BL_PROFILE("StreamParticleContainer::ComputeNextLocation");

  const int nGrow = a_vectorField[0].nGrow();
  SetParticleLocation(a_fromLoc,nGrow);

  const int new_loc_id = a_fromLoc + 1;
  const int offset_from = nCompPt * a_fromLoc;
  const int offset = nCompPt * new_loc_id;

  for (int isub=0; isub<opts.nSubSteps; ++isub)
  {
    if (isub > 0) {
      RedistributeIfNeeded(nGrow);
    }

    for (int lev = 0; lev < Nlev; ++lev)
    {
      const auto& geom = Geom(lev);
      const auto& dx = geom.CellSize();
      const auto& plo = geom.ProbLo();
      const auto& phi = geom.ProbHi();

      for (MyParIter pti(*this, lev); pti.isValid(); ++pti)
      {
        auto& aos = pti.GetArrayOfStructs();
        auto& soa = pti.GetStructOfArrays();
        const FArrayBox& v = a_vectorField[lev][pti];

        for (int pindex=0; pindex<aos.size(); ++pindex)
        {
          ParticleType& p = aos[pindex];
          const int dir = p.idata(1);
          dim3 x = {AMREX_D_DECL(p.pos(0), p.pos(1), p.pos(2))};
          Real t = 0;
          if (tComp >= 0) {
            t = soa.GetRealData((isub==0 ? offset_from : offset) + tComp)[pindex];
          }
          const bool active = !(opts.pathline && p.idata(0) < 0);
          if (p.id() > 0 && active)
          {
            Real dt = a_delta_t;
            bool stop = false;
            if (opts.adaptive_dt)
            {
              dim3 u;
              if (!ntrpv(x,v,dx,plo,phi,u)) {
                Abort("partStream: particle outside the ghost cells of its box");
              }
              Real umag = std::sqrt(AMREX_D_TERM(u[0]*u[0], + u[1]*u[1], + u[2]*u[2]));
              if (umag > 0) {
                dt = std::min(a_delta_t / umag, opts.dt_max);
              } else {
                dt = 0;
                stop = true; // stagnation point
              }
            }
            if (opts.pathline)
            {
              Real trem = opts.t_max - std::abs(t);
              if (trem <= dt) {
                dt = std::max(trem, Real(0));
                stop = true;
              }
            }
            Real scale = 1;
            if (dt > 0)
            {
              if (!RK4(x,dt,v,dx,plo,phi,dir,opts.normalize,scale))
              {
                Abort("bad RK: the step left the ghost cells of the particle's box"
                      " (reduce dt, or raise nGrow or nSubSteps)");
              }
            }
            if (scale < 1) stop = true; // reached the domain boundary
            t += dir * scale * dt;
            if (opts.pathline && stop) {
              p.idata(0) = -(new_loc_id + 1); // final count, including this point
            }
          }
          if (isub < opts.nSubSteps-1) {
            AMREX_D_EXPR(p.pos(0) = x[0], p.pos(1) = x[1], p.pos(2) = x[2]);
          }
          AMREX_D_EXPR(soa.GetRealData(offset + RealData::xloc)[pindex] = x[0],
                       soa.GetRealData(offset + RealData::yloc)[pindex] = x[1],
                       soa.GetRealData(offset + RealData::zloc)[pindex] = x[2]);
          if (tComp >= 0) {
            soa.GetRealData(offset + tComp)[pindex] = t;
          }
        }
      }
    }
  }

  // Valid-point count: lines still active gain the new point (a line that stopped has its final count)
  if (opts.pathline)
  {
    for (int lev = 0; lev < Nlev; ++lev)
    {
      for (MyParIter pti(*this, lev); pti.isValid(); ++pti)
      {
        auto& aos = pti.GetArrayOfStructs();
        for (int pindex=0; pindex<aos.size(); ++pindex)
        {
          ParticleType& p = aos[pindex];
          if (p.idata(0) > 0) {
            p.idata(0) = new_loc_id + 1;
          }
        }
      }
    }
  }
}

void
StreamParticleContainer::
SampleFields(int a_loc, const Vector<MultiFab>& a_field)
{
  BL_PROFILE("StreamParticleContainer::SampleFields");
  if (opts.nSample == 0) return;
  AMREX_ALWAYS_ASSERT(a_field[0].nComp() == AMREX_SPACEDIM + opts.nSample);

  const int nGrow = a_field[0].nGrow();
  SetParticleLocation(a_loc,nGrow);
  const int offset = nCompPt * a_loc + sComp;

  Vector<Real> vals(opts.nSample);
  for (int lev = 0; lev < Nlev; ++lev)
  {
    const auto& geom = Geom(lev);
    const auto& dx = geom.CellSize();
    const auto& plo = geom.ProbLo();
    const auto& phi = geom.ProbHi();

    for (MyParIter pti(*this, lev); pti.isValid(); ++pti)
    {
      auto& aos = pti.GetArrayOfStructs();
      auto& soa = pti.GetStructOfArrays();
      const FArrayBox& f = a_field[lev][pti];

      for (int pindex=0; pindex<aos.size(); ++pindex)
      {
        ParticleType& p = aos[pindex];
        if (p.id() > 0)
        {
          dim3 x = {AMREX_D_DECL(p.pos(0), p.pos(1), p.pos(2))};
          if (!ntrp(x,f,AMREX_SPACEDIM,opts.nSample,dx,plo,phi,vals.data())) {
            Abort("partStream: sample point outside the ghost cells of its box");
          }
          for (int c=0; c<opts.nSample; ++c) {
            soa.GetRealData(offset + c)[pindex] = vals[c];
          }
        }
      }
    }
  }
}

Vector<std::string>
StreamParticleContainer::
RealCompNames(const Vector<std::string>& a_sampleNames) const
{
  AMREX_ALWAYS_ASSERT(a_sampleNames.size() == opts.nSample);
  Vector<std::string> ptNames = {AMREX_D_DECL("x", "y", "z")};
  if (tComp >= 0) ptNames.push_back("time");
  for (const auto& n : a_sampleNames) ptNames.push_back(n);

  Vector<std::string> names;
  for (int j=0; j<nPtsOnStrm; ++j) {
    for (const auto& n : ptNames) {
      names.push_back(n + "_" + std::to_string(j));
    }
  }
  return names;
}

void
StreamParticleContainer::
WriteStreamAsTecplot(const std::string& outFile,
                     const Vector<std::string>& a_sampleNames,
                     int a_precision)
{
  AMREX_ALWAYS_ASSERT(a_sampleNames.size() == opts.nSample);

  // Set location to first point on stream to guarantee partner line is local
  SetParticleLocation(0,1);

  // Create a folder and have each processor write their own data, one file per streamline
  auto myProc = ParallelDescriptor::MyProc();
  auto nProcs = ParallelDescriptor::NProcs();

  if (!amrex::UtilCreateDirectory(outFile, 0755))
    amrex::CreateDirectoryFailed(outFile);
  ParallelDescriptor::Barrier();

  bool will_write = false;
  for (int lev = 0; lev < Nlev && !will_write; ++lev)
  {
    for (MyParIter pti(*this, lev); pti.isValid() && !will_write; ++pti)
    {
      auto& aos = pti.GetArrayOfStructs();
      auto& soa = pti.GetStructOfArrays();

      for (int pindex=0; pindex<aos.size() && !will_write; ++pindex)
      {
        ParticleType& p = aos[pindex];
        will_write |= (p.id() > 0);
      }
    }
  }

  if (will_write)
  {
    std::string fileName = outFile + "/str_";
    fileName = Concatenate(fileName,myProc) + ".dat";
    std::ofstream ofs(fileName.c_str());
    if (a_precision > 0) {
      ofs << std::setprecision(a_precision);
    }
    ofs << "VARIABLES = " << AMREX_D_TERM("X ", "Y ", "Z");
    if (AMREX_SPACEDIM == 3 && nCompPt > AMREX_SPACEDIM) {
      ofs << " ";
    }
    if (tComp >= 0) {
      ofs << "\"time\" ";
    }
    for (const auto& n : a_sampleNames) {
      ofs << "\"" << n << "\" ";
    }
    ofs << '\n';

    for (int lev = 0; lev < Nlev; ++lev)
    {
      for (MyParIter pti(*this, lev); pti.isValid(); ++pti)
      {
        auto& aos = pti.GetArrayOfStructs();
        auto& soa = pti.GetStructOfArrays();

        for (int pindex=0; pindex<aos.size(); ++pindex)
        {
          const ParticleType& p = aos[pindex];
          const int nPts = opts.pathline ? NumValid(p) : nPtsOnStrm;
          ofs << "ZONE I=1 J=" << nPts << " k=1 FORMAT=POINT\n";
          for (int j=0; j<nPts; ++j)
          {
            int offset = j*nCompPt;
            for (int c=0; c<nCompPt; ++c)
            {
              ofs << soa.GetRealData(offset + c)[pindex] << " ";
            }
            ofs << '\n';
          }
        }
      }
    }
    ofs.close();
  }
}

void
StreamParticleContainer::
PrintSummary() const
{
  if (!opts.pathline) return;
  Long nLines = 0, nStopped = 0, nPtsMin = nPtsOnStrm, nPtsMax = 0;
  Real tmin = std::numeric_limits<Real>::max(), tmax = std::numeric_limits<Real>::lowest();
  for (int lev = 0; lev < Nlev; ++lev)
  {
    for (ParConstIter<0,3,0,0> pti(*this, lev); pti.isValid(); ++pti)
    {
      const auto& aos = pti.GetArrayOfStructs();
      const auto& soa = pti.GetStructOfArrays();
      for (int pindex=0; pindex<aos.size(); ++pindex)
      {
        const ParticleType& p = aos[pindex];
        if (p.id() <= 0) continue;
        const int n = NumValid(p);
        ++nLines;
        if (p.idata(0) < 0) ++nStopped;
        nPtsMin = std::min(nPtsMin, Long(n));
        nPtsMax = std::max(nPtsMax, Long(n));
        const Real t = soa.GetRealData((n-1)*nCompPt + tComp)[pindex];
        tmin = std::min(tmin, t);
        tmax = std::max(tmax, t);
      }
    }
  }
  ParallelDescriptor::ReduceLongSum(nLines);
  ParallelDescriptor::ReduceLongSum(nStopped);
  ParallelDescriptor::ReduceLongMin(nPtsMin);
  ParallelDescriptor::ReduceLongMax(nPtsMax);
  ParallelDescriptor::ReduceRealMin(tmin);
  ParallelDescriptor::ReduceRealMax(tmax);
  Print() << "Pathlines: " << nLines << " lines, " << nStopped << " stopped early (boundary, stagnation or t_max); "
          << "points per line " << nPtsMin << " to " << nPtsMax << "; final time "
          << tmin << " to " << tmax << std::endl;
}
