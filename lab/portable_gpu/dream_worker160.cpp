// PINNED_HOOK
#include <cerrno>
#include <pthread.h>
#include <sched.h>
using namespace im160;
namespace {
constexpr ns duration = 40000000;
pthread_barrier_t gate;
struct Task {
    int k, id, core;
    Window window;
    uint64_t value;
};
void* trial(void* ptr) {
    Task& task = *static_cast<Task*>(ptr);
    cpu_set_t target;
    CPU_ZERO(&target);
    CPU_SET(task.core,&target);
    assert(pthread_setaffinity_np(pthread_self(), sizeof(target), &target)==0);
    assert(sched_getcpu()==task.core);
    (void)auxiliary();
    (void)sample();
    auto status=pthread_barrier_wait(&gate);
    assert(status==0 || status==PTHREAD_BARRIER_SERIAL_THREAD);
    auto& w=task.window;
    w.enter();
    if (task.k==2 && task.id==1) {
        timespec remaining{0,duration};
        while (nanosleep(&remaining,&remaining)!=0) assert(errno==EINTR);
    } else if (task.k>0) {
        uint64_t value=task.id+1;
        do {
            for(int i=0;i<4096;++i) value=value*1664525u+1013904223u;
        } while (clock_ns(CLOCK_THREAD_CPUTIME_ID)-w.start.cpu < duration);
        task.value=value;
    }
    w.leave();
    assert(sched_getcpu()==task.core);
    return nullptr;
}
void print(const Reading& r, const Counters& c) {
    printf(" %lld %lld %lld %ld %ld %ld %ld %lld",
           (long long)r.left,(long long)r.cpu,(long long)r.right,
           c.voluntary,c.involuntary,c.minor,c.major,c.queued);
}
} // namespace
int main() {
    cpu_set_t mask;
    assert(sched_getaffinity(0,sizeof(mask),&mask)==0);
    int cores[2]={-1,-1};
    for (int i=0,count=0;i<CPU_SETSIZE && count<2;++i)
        if(CPU_ISSET(i,&mask)) cores[count++]=i;
    assert(cores[1]>=0);
    assert(pthread_barrier_init(&gate,nullptr,2)==0);
    for(int k=0;k<4;++k){
        pthread_t peer;
        Task tasks[2]{};
        for(int id=0;id<2;++id){
            tasks[id]={k,id,cores[k==3?0:id],{},0};
        }
        assert(pthread_create(&peer,nullptr,trial,&tasks[1])==0);
        trial(&tasks[0]);
        assert(pthread_join(peer,nullptr)==0);
        for(const auto& task:tasks){
            printf("%d %d %d %llu",k,task.id,task.core,(unsigned long long)task.value);
            print(task.window.start,task.window.before);
            print(task.window.end,task.window.after);
            puts("");
        }
    }
    assert(pthread_barrier_destroy(&gate)==0);
    assert(fflush(stdout)==0 && !ferror(stdout));
}
