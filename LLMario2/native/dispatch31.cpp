// Exercise the exact dispatch code with an intercepted pipeline lookup.
// No GPU work is included in these microbenchmarks.
#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"
#include "ggml-impl.h"
#include "ggml-metal-tuning.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

static thread_local std::string last_name;
static thread_local bool record = true;
static thread_local volatile int sink;
static int token;
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline(ggml_metal_library_t,const char *name) {
    if (record) last_name = name;
    sink = name[0];
    return {reinterpret_cast<ggml_metal_pipeline_t>(&token)};
}
ggml_metal_cv_t ggml_metal_cv_init() { abort(); }
void ggml_metal_cv_free(ggml_metal_cv_t) { abort(); }
void ggml_metal_cv_set_bool(ggml_metal_cv_t,bool,int32_t) { abort(); }
void ggml_metal_cv_set_int16(ggml_metal_cv_t,int16_t,int32_t) { abort(); }
ggml_metal_pipeline_with_params ggml_metal_library_compile_pipeline(ggml_metal_library_t,const char*,const char*,ggml_metal_cv_t){abort();}
void ggml_metal_pipeline_free(ggml_metal_pipeline_t) {}
#include "keys.inc"
#include "before.inc"
#include "after.inc"

namespace unmodified { struct fa_vec_cfg_t { int8_t Q; int8_t NE; }; } namespace control { unmodified::fa_vec_cfg_t pick(int,int,int,int,int64_t,int64_t); }
using namespace ggml_metal_tuning;
static ggml_tensor a{}, b{}, op{};
static void attention() {
    for (int family: {6,7,8,9,10,11,99}) for (int dt: {1,2,8,30})
    for (int dk: {32,64,96,128,192,256,320,512,576})
    for (int dv: {32,64,96,128,192,256,512})
    for (int kv: {128,1023,1024,4095,4096,16383,16384,32768})
    for (int q: {1,2,3,4,5,9}) {
        auto ref = control::pick(family,dt,dk,dv,kv,q);
        for (int n=0;n<2;n++) {
            auto now = fa_vec_pick(family,dt,dk,dv,kv,q);
            assert(now.Q==ref.Q && now.NE==ref.NE);
        }
    }
}
template<class F> double time_ns(int n, F f) {
    auto start=std::chrono::steady_clock::now();
    for (int i=0;i<n;i++) f(i);
    return std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/n;
}
int main() {
    std::thread other(attention);
    attention();
    other.join();
    fa_vec_set_override({7,3});
    assert(fa_vec_pick(9,1,128,128,4096,1).Q==7);
    fa_vec_clear_override();
    assert(fa_vec_pick(9,1,128,128,4096,1).Q!=7);
    auto cache=ggml_metal_pipelines_init();
    std::vector<int> tags(4096);
    for (int i=0;i<4096;i++) {
        std::string name=std::to_string(i)+std::string(i%128,'x');
        ggml_metal_pipelines_add(cache,name.c_str(),reinterpret_cast<ggml_metal_pipeline_t>(&tags[i]));
    }
    for (int i=0;i<4096;i++) {
        std::string name=std::to_string(i)+std::string(i%128,'x');
        assert(ggml_metal_pipelines_get(cache,name.c_str())==reinterpret_cast<ggml_metal_pipeline_t>(&tags[i]));
    }
    assert(!ggml_metal_pipelines_get(cache,"missing"));
    ggml_metal_pipelines_free(cache);
    op.src[0]=&a; op.src[1]=&b; b.type=GGML_TYPE_F32;
    a.ne[1]=1024; b.ne[1]=1;
    int checks=0;
    for(auto type:{GGML_TYPE_F16,GGML_TYPE_F32,GGML_TYPE_Q4_0,GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,
                   GGML_TYPE_Q6_K,GGML_TYPE_Q8_0,GGML_TYPE_IQ2_XS,GGML_TYPE_IQ3_XXS,GGML_TYPE_MXFP4})
    for(int k:{256,512,1024,2048,4096}) for(int z:{1,2,4}) for(int w:{1,3}) {
        a.type=type;a.ne[0]=b.ne[0]=k;a.ne[2]=a.ne[3]=1;b.ne[2]=z;b.ne[3]=w;
        auto x=before(nullptr,&op);
        auto name=last_name;
        auto y=after(nullptr,&op);
        assert(name==last_name && x.nsg==y.nsg && x.nr0==y.nr0 && x.nr1==y.nr1 && x.smem==y.smem);
        ++checks;
    }
    fprintf(stderr,"matvec %d, attention %d geometries per thread, pipeline keys 4096 passed\n",checks,7*4*9*7*8*6);
    record=false;
    b.ne[2]=b.ne[3]=1;a.type=GGML_TYPE_Q4_K;
    puts("round,arm,attention_ns,matvec_key_ns");
    for (int i=0;i<12;i++) for(int j=0;j<2;j++) {
        bool old=(i%2)==j;

        auto mv=old?before:after;
        auto bench=[](auto f){return time_ns(60000,[&](int t){sink=f(9,GGML_TYPE_F16,128,128,4096+t%256,1).Q;});};
        double x=old?bench(control::pick):bench(fa_vec_pick);
        double y=time_ns(60000,[&](int){sink=mv(nullptr,&op).nr0;});
        printf("%d,%s,%.3f,%.3f\n",i,old?"p30":"p31",x,y);
    }
}
