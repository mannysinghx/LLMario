#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#define p19 previous
#include "p26.h"
#undef p19
#include "p19-max.h"

using kernel = int (*)(const float *, int);
static volatile int sink;
double measure(kernel f, float * data, int n) {
    auto start = std::chrono::steady_clock::now();
    for (int i=0;i<200;++i) {
        data[0] = -float(i);
        sink=f(data,n);
    }
    return std::chrono::duration<double,std::micro>(
        std::chrono::steady_clock::now()-start).count()/200;
}

int main() {
    std::mt19937 rng(26);
    std::vector<float> buf(262145);
    float * x=buf.data()+1;
    int cases=0;
    auto check=[&](int n) {
        int expected=previous::unique_max(x,n);
        assert(p19::unique_max(x,n)==expected);
        ++cases;
    };
    assert(p19::unique_max(nullptr,1)==-1);
    for (int n: {0,1,3,4,15,16,255,256,257,511,512,513,4099,32768,151936,201088,262144}) {
        for (int r=0;r<60;++r) {
            for (int j=0;j<n;++j) x[j]=float(rng()%1000000);
            check(n);
            if (!n) continue;
            x[rng()%n]=x[n-1]=FLT_MAX;
            check(n);
            x[rng()%n]=r%3==0?NAN:r%3==1?INFINITY:-INFINITY;
            check(n);
        }
        std::fill(x,x+n,-FLT_MAX);
        check(n);
        if (n>2) {
            x[0]=0; x[1]=-0.f;
            check(n);
            x[n-1]=1; check(n);
        }
    }
    for (int n : {512,513,767,768,769,4097}) {
        std::fill(x,x+n,-3.f);
        x[255]=x[256]=5.f;
        check(n);
        x[n-1]=6.f; // a later block or a tail can undo an earlier tie
        check(n);
        x[n-2]=6.f;
        check(n);
        x[0]=NAN;
        check(n);
        for (int j=0;j<n;++j) x[j]=float(n-j);
        check(n);
    }
    std::fprintf(stderr,"%d differential cases passed\n",cases);
    std::puts("vocabulary,distribution,round,p26_us,p27_us");
    for (int n: {32768,151936,201088,262144}) {
        for (bool ordered: {false,true}) {
            for (int i=0;i<6;++i) {
                for (int j=0;j<n;++j) x[j]=ordered?float(j):float(rng()%10000000);
                check(n);
                double a,b;
                if (i%2) b=measure(p19::unique_max,x,n);
                a=measure(previous::unique_max,x,n);
                if (!(i%2)) b=measure(p19::unique_max,x,n);
                std::printf("%d,%s,%d,%.3f,%.3f\n",n,ordered?"ascending":"random",i,a,b);
            }
        }
    }
}
