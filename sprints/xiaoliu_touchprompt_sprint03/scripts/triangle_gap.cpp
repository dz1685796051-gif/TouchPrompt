#include <BulletCollision/NarrowPhaseCollision/btGjkPairDetector.h>
#include <BulletCollision/NarrowPhaseCollision/btGjkEpaPenetrationDepthSolver.h>
#include <BulletCollision/NarrowPhaseCollision/btVoronoiSimplexSolver.h>
#include <BulletCollision/NarrowPhaseCollision/btPointCollector.h>
#include <BulletCollision/CollisionShapes/btTriangleShape.h>
#include <BulletCollision/CollisionShapes/btSphereShape.h>
#include <BulletCollision/CollisionShapes/btCapsuleShape.h>
#include <BulletCollision/CollisionShapes/btBoxShape.h>
#include <cmath>
#include <limits>

static btVector3 v(const double* p){return btVector3(p[0],p[1],p[2]);}
extern "C" int nearest_triangle(int kind,const double* size,const double* tri,int n,double* out){
    if(n<=0 || kind<0 || kind>2) return -1;
    btSphereShape sphere(size[0]); btCapsuleShapeZ capsule(size[0],2*size[1]);
    btBoxShape box(v(size)); box.setMargin(0);
    const btConvexShape* shape=kind==0?(const btConvexShape*)&sphere:kind==1?(const btConvexShape*)&capsule:(const btConvexShape*)&box;
    btDiscreteCollisionDetectorInterface::ClosestPointInput in;
    in.m_transformA.setIdentity(); in.m_transformB.setIdentity();
    double best=std::numeric_limits<double>::infinity();int id=-1;
    for(int i=0;i<n;++i){ const double* p=tri+9*i;
        btTriangleShape face(v(p),v(p+3),v(p+6));face.setMargin(0);
        btVoronoiSimplexSolver simplex;btGjkEpaPenetrationDepthSolver epa;
        btGjkPairDetector gjk(shape,&face,&simplex,&epa);btPointCollector pair;
        gjk.getClosestPoints(in,pair,nullptr);
        if(!pair.m_hasResult || !std::isfinite(pair.m_distance)) return -2;
        if(pair.m_distance<best){ best=pair.m_distance; id=i; out[0]=best;
            for(int k=0;k<3;k++)out[k+1]=pair.m_pointInWorld[k]; }
    }return id;
}
