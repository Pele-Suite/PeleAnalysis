#ifndef STREAM_PARTICLE_CONTAINER_H_
#define STREAM_PARTICLE_CONTAINER_H_

#include <limits>
#include <AMReX_Particles.H>

// Layout of the data stored at each point along a line.  The positions are
// always first.  In pathline mode the time follows, then any sampled fields.
struct RealData
{
  enum {
    AMREX_D_DECL(xloc = 0,
                 yloc,
                 zloc),
    ncomp
  };
};

// Options for the integration.  The defaults reproduce the original streamline tool.
struct StreamOptions
{
  bool pathline     = false; // store a time per point; stop a line at the domain boundary or t_max
  bool normalize    = true;  // integrate the unit vector field (streamlines) or the field itself
  bool adaptive_dt  = false; // per-particle step dt = (step length) / |u|
  bool exact_level  = false; // keep each particle on the finest level covering it
  int  nSample      = 0;     // number of sampled field components stored per point
  int  nSubSteps    = 1;     // integration steps per stored point
  amrex::Real dt_max = std::numeric_limits<amrex::Real>::max(); // cap on the adaptive step
  amrex::Real t_max  = std::numeric_limits<amrex::Real>::max(); // stop time of a pathline
};

class StreamParticleContainer
  : public amrex::ParticleContainer<0, 3, 0, 0>
{
public:

  using MyParIter = amrex::ParIter<0, 3, 0, 0>;

  StreamParticleContainer (int                                               a_nPtsOnStrm,
                           const amrex::Vector<amrex::Geometry>            & a_geoms,
                           const amrex::Vector<amrex::DistributionMapping> & a_dmaps,
                           const amrex::Vector<amrex::BoxArray>            & a_bas,
                           const amrex::Vector<int>                        & a_rrs,
                           const StreamOptions                             & a_opts = StreamOptions());

  void InitParticles(const amrex::Vector<amrex::Vector<amrex::Real>>& a_locs, bool bi_directional = true);

  void SetParticleLocation(int a_streamPos, int a_nGrow);

  // a_delta_t: the physical time step, or (adaptive_dt) the step length
  void ComputeNextLocation(int                                    a_fromLoc,
                           amrex::Real                            a_delta_t,
                           const amrex::Vector<amrex::MultiFab> & a_vectorField);

  // Interpolate the sampled components (stored after the velocity in a_field) at point a_loc
  void SampleFields(int                                    a_loc,
                    const amrex::Vector<amrex::MultiFab> & a_field);

  // a_precision < 0: the stream's default (6 significant digits)
  void WriteStreamAsTecplot(const std::string& outfile,
                            const amrex::Vector<std::string>& a_sampleNames = {},
                            int a_precision = -1);

  // Pathline mode: print how many lines stopped and the range of their final times
  void PrintSummary() const;

  // Names of every runtime real component, for WritePlotFile
  amrex::Vector<std::string> RealCompNames(const amrex::Vector<std::string>& a_sampleNames) const;

  // Number of valid points on the line of each particle (pathline mode stops lines early)
  static int NumValid(const ParticleType& p) { return std::abs(p.idata(0)); }

protected:
  int Nlev;
  int nPtsOnStrm;
  int sizeOfRealStreamData;
  int nCompPt;      // reals stored per point
  int tComp;        // offset of the time within a point (-1: none)
  int sComp;        // offset of the first sampled field within a point
  StreamOptions opts;
  amrex::Vector<amrex::BoxArray> crseFineBA; // level lev+1 grids coarsened to level lev (exact_level)

  bool NeedsMove(const amrex::Real* x, int lev, const amrex::Box& gbx,
                 const amrex::Real* dx, const amrex::Real* plo) const;
  void RedistributeIfNeeded(int a_nGrow);

private:

};

#endif
