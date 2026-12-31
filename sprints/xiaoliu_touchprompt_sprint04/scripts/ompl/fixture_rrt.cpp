#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/base/SpaceInformation.h>
#include <ompl/base/ProblemDefinition.h>
#include <ompl/base/ScopedState.h>
#include <ompl/geometric/planners/rrt/RRTConnect.h>
#include <ompl/geometric/PathGeometric.h>
#include <ompl/util/RandomNumbers.h>
#include <algorithm>
#include <memory>
namespace ob=ompl::base;
namespace og=ompl::geometric;
using Test=int(*)(const double*,const double*);
static const double* values(const ob::State* s){return s->as<ob::RealVectorStateSpace::StateType>()->values;}
class Edge final: public ob::MotionValidator {
    Test test;
public:
    Edge(const ob::SpaceInformationPtr &si,Test f):MotionValidator(si),test(f){}
    bool checkMotion(const ob::State *a,const ob::State *b) const override{return test(values(a),values(b))==1;}
    bool checkMotion(const ob::State *a,const ob::State *b,std::pair<ob::State*,double>&v) const override{if(checkMotion(a,b))return true;v.second=0.;if(v.first)si_->copyState(v.first,a);return false;}
};
extern "C" int solve_fixture(const double *lo,const double *hi,const double *start,const double *goal,Test test,double *out,int cap){
    try { static bool seeded=false;if(!seeded){ompl::RNG::setSeed(404);seeded=true;}
        auto sp=std::make_shared<ob::RealVectorStateSpace>(7);ob::RealVectorBounds bounds(7);
        for(int i=0;i<7;++i){bounds.setLow(i,lo[i]);bounds.setHigh(i,hi[i]);}sp->setBounds(bounds);
        auto si=std::make_shared<ob::SpaceInformation>(sp);si->setStateValidityChecker([&](const ob::State*s){return si->satisfiesBounds(s)&&test(values(s),values(s))==1;});si->setMotionValidator(std::make_shared<Edge>(si,test));si->setup();ob::ScopedState<> a(sp),b(sp);for(int i=0;i<7;++i){a[i]=start[i];b[i]=goal[i];}
        auto def=std::make_shared<ob::ProblemDefinition>(si);def->setStartAndGoalStates(a,b,1e-9);auto plan=std::make_shared<og::RRTConnect>(si);plan->setRange(.040);plan->setProblemDefinition(def);plan->setup();auto st=plan->solve(ob::timedPlannerTerminationCondition(5.));if(st!=ob::PlannerStatus::EXACT_SOLUTION)return 0;
        auto path=std::dynamic_pointer_cast<og::PathGeometric>(def->getSolutionPath());if(!path || path->getStateCount()>(size_t)cap)return -1;
        int n=0;for(auto s:path->getStates()){std::copy_n(values(s),7,out+7*n);++n;}return n;
    }catch(...){return -2;}
}
