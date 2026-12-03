#include <algorithm>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_BCUtil.H>
#include <StreamPC.H>

using namespace amrex;

static
Vector<Vector<Real>>
GetSeedLocations (const StreamParticleContainer& spc)
{
  Vector<Vector<Real>> locs;

  ParmParse pp;
  int nc=pp.countval("oneSeedPerCell");
  int ni=pp.countval("isoFile");
  int ns=pp.countval("seedLoc");
  int nrL=pp.countval("seedRakeL");
  int nrR=pp.countval("seedRakeR");
  AMREX_ALWAYS_ASSERT((nc>0) ^ ((ni>0) ^ ((ns>0) ^ ((nrL>0) && nrR>0))));
  if (nc>0)
  {
    int finestLevel = spc.numLevels() - 1;
    std::vector< std::pair<int,Box> > isects;
    FArrayBox mask;
    for (int lev=0; lev<=finestLevel; ++lev)
    {
      const auto& geom = spc.Geom(lev);
      const auto& dx = geom.CellSize();
      const auto& plo = geom.ProbLo();

      BoxArray baf;
      if (lev < finestLevel) {
        baf = BoxArray(spc.ParticleBoxArray(lev+1)).coarsen(spc.GetParGDB()->refRatio(lev));
      }
      for (MFIter mfi = spc.MakeMFIter(lev); mfi.isValid(); ++mfi)
      {
        const Box& tile_box  = mfi.tilebox();
        if (BL_SPACEDIM<3 || tile_box.contains(IntVect(AMREX_D_DECL(0,50,107)))) {

          mask.resize(tile_box,1);
          mask.setVal(1);
          if (lev < finestLevel) {
            isects = baf.intersections(tile_box);
            for (const auto& p : isects) {
              mask.setVal(0,p.second,0,1);
            }
          }

          for (IntVect iv = tile_box.smallEnd(); iv <= tile_box.bigEnd(); tile_box.next(iv))
          {
            if (mask(iv,0) > 0)
            {
              locs.push_back({AMREX_D_DECL(plo[0] + (iv[0] + 0.5)*dx[0],
                                           plo[1] + (iv[1] + 0.5)*dx[1],
                                           plo[2] + (iv[2] + 0.5)*dx[2])});
            }
          }
        }
      }
    }
  }
  else if (ni>0)
  {
    // Read in isosurface
    AMREX_ALWAYS_ASSERT(AMREX_SPACEDIM==3);
    std::string isoFile; pp.get("isoFile",isoFile);
    if (ParallelDescriptor::IOProcessor())
      std::cerr << "Reading isoFile... " << isoFile << std::endl;

    std::ifstream ifs;
    ifs.open(isoFile.c_str());
    std::string line;
    std::getline(ifs,line);
    auto surfNames = Tokenize(line,std::string(", "));
    int nCompSeedNodes = surfNames.size();
    int nElts, nodesPerElt;
    ifs >> nElts;
    ifs >> nodesPerElt;

    FArrayBox tnodes;
    tnodes.readFrom(ifs);
    int nSeedNodes = tnodes.box().numPts();

    Real* ndat = tnodes.dataPtr();
    for (int i=0; i<nSeedNodes; ++i)
    {
      int o=i*nCompSeedNodes;
      locs.push_back({AMREX_D_DECL(ndat[o+0], ndat[o+1], ndat[o+2])});
    }
    tnodes.clear();

    Vector<int> faceData(nElts*nodesPerElt);
    ifs.read((char*)faceData.dataPtr(),sizeof(int)*faceData.size());
    ifs.close();
  }
  else if (pp.countval("seedLoc")>0)
  {
    Vector<Real> loc(BL_SPACEDIM);
    pp.getarr("seedLoc",loc,0,BL_SPACEDIM);
    locs.push_back({AMREX_D_DECL(loc[0], loc[1], loc[2])});
  }
  else
  {
    int seedRakeNum;
    pp.get("seedRakeNum",seedRakeNum);
    AMREX_ALWAYS_ASSERT(seedRakeNum >= 2);
    Vector<Real> locL(BL_SPACEDIM), locR(BL_SPACEDIM);
    pp.getarr("seedRakeL",locL,0,BL_SPACEDIM);
    pp.getarr("seedRakeR",locR,0,BL_SPACEDIM);

    for (int i=0; i<seedRakeNum; ++i) {
      locs.push_back({AMREX_D_DECL(locL[0] + (i/double(seedRakeNum-1))*(locR[0] - locL[0]),
                                   locL[1] + (i/double(seedRakeNum-1))*(locR[1] - locL[1]),
                                   locL[2] + (i/double(seedRakeNum-1))*(locR[2] - locL[2]))});
    }
  }
  return locs;
}

// Inputs (all but infile optional; the defaults reproduce the original streamline tool):
//   infile             plotfile
//   mode               streamline (default) or pathline
//   bi_directional     integrate both ways from each seed (default 1 for streamline, 0 for pathline;
//                      a backward pathline carries negative time)
//   normalize_velocity integrate the unit velocity (default 1 for streamline, 0 for pathline)
//   sample_vars        plotfile variables to interpolate at each point (default none)
//   Nsteps             points stored per line (default 50)
//   hRK                step length as a fraction of the finest cell size (default 0.1, at most 0.5)
//   dt                 pathline only: a fixed physical time step; without it the step is
//                      adaptive, dt = hRK*dx_finest/|u|, capped by dt_max
//   dt_max, t_max      pathline only: cap on the adaptive step; stop time of each line
//   nSubSteps          integration steps per stored point (default 1); hRK and dt are per
//                      integration step, so points are stored every nSubSteps*hRK*dx (or nSubSteps*dt)
//   exact_level        keep each particle on the finest level covering it (default 1 for pathline)
//   nGrow              ghost cells of the loaded fields (default 3)
//   outfile, tecfile   outputs (default junkPlt, tec.dat); tecPrecision digits in tecfile
int
main (int   argc,
      char* argv[])
{
  Initialize(argc,argv);
  {
    ParmParse pp;

    std::string infile; pp.get("infile",infile);

    std::string mode = "streamline";
    pp.query("mode",mode);
    AMREX_ALWAYS_ASSERT(mode == "streamline" || mode == "pathline");
    const bool pathline = (mode == "pathline");

    StreamOptions opts;
    opts.pathline = pathline;
    opts.normalize = !pathline;
    pp.query("normalize_velocity",opts.normalize);
    bool bi_directional = !pathline;
    pp.query("bi_directional",bi_directional);
    opts.exact_level = pathline;
    pp.query("exact_level",opts.exact_level);
    pp.query("nSubSteps",opts.nSubSteps);
    AMREX_ALWAYS_ASSERT(opts.nSubSteps >= 1);

    Vector<std::string> sampleNames;
    int nsv = pp.countval("sample_vars");
    if (nsv > 0) pp.getarr("sample_vars",sampleNames,0,nsv);
    opts.nSample = sampleNames.size();

    Vector<std::string> inVarNames = {AMREX_D_DECL("x_velocity", "y_velocity", "z_velocity")};
    for (const auto& n : sampleNames) inVarNames.push_back(n);

    PlotFileData pf(infile);
    {
      const auto& pfNames = pf.varNames();
      for (const auto& n : inVarNames) {
        if (std::find(pfNames.begin(), pfNames.end(), n) == pfNames.end()) {
          Abort("partStream: variable " + n + " not in " + infile);
        }
      }
    }
    int finestLevel = pf.finestLevel();
    Vector<Geometry> geoms(finestLevel+1);
    Vector<BoxArray> grids(finestLevel+1);
    Vector<DistributionMapping> dms(finestLevel+1);
    Vector<int> ratios(finestLevel);

    Array<int,AMREX_SPACEDIM> is_per = {AMREX_D_DECL(0, 0, 0)};
    RealBox rb(pf.probLo(),pf.probHi());

    int nComp = inVarNames.size();
    int Nlev = finestLevel + 1;
    Vector<Vector<MultiFab>> pfdata(Nlev);
    for (int lev=0; lev<Nlev; ++lev) {
      geoms[lev].define(pf.probDomain(lev),rb,pf.coordSys(),is_per);
      grids[lev] = pf.boxArray(lev);
      dms[lev] = pf.DistributionMap(lev);
      if (lev < finestLevel) ratios[lev] = pf.refRatio(lev);

      pfdata[lev].resize(nComp);
      for (int d=0; d<nComp; ++d) {
        pfdata[lev][d] = pf.get(lev,inVarNames[d]);
      }
    }

    Real time=0;
    PhysBCFunctNoOp f;
    PCInterp cbi;
    BCRec bc;
    int nGrow = 3;
    pp.query("nGrow",nGrow);
    AMREX_ALWAYS_ASSERT(nGrow>=1);
    Vector<BCRec> domBCs(nComp);
    for (auto& b : domBCs) {
      for (int d=0; d<AMREX_SPACEDIM; ++d) {
        b.setLo(d,BCType::foextrap);
        b.setHi(d,BCType::foextrap);
      }
    }
    Vector<MultiFab> vectorField(Nlev);
    for (int lev=0; lev<Nlev; ++lev) {
      vectorField[lev].define(grids[lev],dms[lev],nComp,nGrow);
      for (int d=0; d<nComp; ++d) {
        if (lev==0) {
          FillPatchSingleLevel(vectorField[lev],time,{&pfdata[lev][d]},{time},0,d,1,geoms[0],f,0);
        }
        else
        {
          FillPatchTwoLevels(vectorField[lev],time,{&pfdata[lev-1][d]},{time},{&pfdata[lev][d]},{time},0,d,1,
                             geoms[lev-1],geoms[lev],f,0,f,0,ratios[lev-1]*IntVect::Unit,&cbi,{bc},0);
        }
      }
      vectorField[lev].FillBoundary(geoms[lev].periodicity());
      // Ghost cells outside the domain: first-order extrapolation (they were left unset before)
      FillDomainBoundary(vectorField[lev],geoms[lev],domBCs);
    }
    pfdata.clear();

    Real hRK = 0.1; pp.query("hRK",hRK);
    AMREX_ALWAYS_ASSERT(hRK>=0 && hRK<=0.5);
    Real dt = hRK * geoms[finestLevel].CellSize()[0];
    if (pathline)
    {
      if (pp.contains("dt")) {
        pp.get("dt",dt);
        AMREX_ALWAYS_ASSERT(dt > 0);
      } else {
        opts.adaptive_dt = true; // dt above is then the step length
      }
      pp.query("dt_max",opts.dt_max);
      pp.query("t_max",opts.t_max);
      AMREX_ALWAYS_ASSERT(opts.dt_max > 0 && opts.t_max > 0);
    }

    int Nsteps = 50;
    pp.query("Nsteps",Nsteps);
    StreamParticleContainer spc(Nsteps,geoms,dms,grids,ratios,opts);

    auto locs = GetSeedLocations(spc);

    spc.InitParticles(locs, bi_directional);

    if (pathline || opts.nSample > 0) {
      Print() << mode << "s from " << locs.size() << " seeds, " << Nsteps << " points each"
              << (opts.adaptive_dt ? ", adaptive dt, step length " : ", dt ") << dt
              << ", " << opts.nSubSteps << " steps per stored point"
              << (opts.normalize ? ", unit velocity" : "")
              << ", " << opts.nSample << " sampled fields" << std::endl;
    }

    spc.SampleFields(0,vectorField);
    for (int step=0; step<Nsteps-1; ++step)
    {
      //Print() << "step " << step << std::endl;
      spc.ComputeNextLocation(step,dt,vectorField);
      spc.SampleFields(step+1,vectorField);
    }
    spc.PrintSummary();

    std::string outfile = "junkPlt";
    pp.query("outfile",outfile);
    Print() << "Writing paticles to " << outfile << std::endl;
    if (pathline || opts.nSample > 0) {
      spc.WritePlotFile(outfile, "particles", spc.RealCompNames(sampleNames),
                        {"npts", "dir", "partner"});
    } else {
      spc.WritePlotFile(outfile, "particles");
    }

    std::string tecfile = "tec.dat";
    pp.query("tecfile",tecfile);
    int tecPrecision = -1;
    pp.query("tecPrecision",tecPrecision);
    Print() << "Writing " << mode << "s in Tecplot ascii format to " << tecfile << std::endl;
    spc.WriteStreamAsTecplot(tecfile, sampleNames, tecPrecision);
  }
  Finalize();
  return 0;
}
