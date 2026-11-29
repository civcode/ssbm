// Standalone baseline C++17 test; no OpenCV or ISA flags required.
// Assertions must remain enabled.
#include "../src/MatcherScratch.h"
#include "../src/ReverseCheck.h"
#include <vector>
#include <random>
#include <cassert>
#include <cstdio>
#ifdef NDEBUG
#error assertions required
#endif
using namespace mycv::detail;
bool oracle(const unsigned* a,int n){std::vector<std::pair<unsigned,int>> minima;for(int i=0;i<n;++i){if(i&&a[i-1]<=a[i])continue;int j=i+1;while(j<n&&a[j]==a[i])++j;if(i==0&&j==n)continue;if(j<n&&a[j]<=a[i])continue;minima.emplace_back(a[i],i);}std::sort(minima.begin(),minima.end());return !minima.empty()&&minima[0].second==n-1;}
int main(){int c=0;unsigned a[513];for(int n=0;n<=10;++n){int lim=1;for(int i=0;i<n;++i)lim*=3;for(int k=0;k<lim;++k){int v=k;for(int i=0;i<n;++i){a[i]=v%3;v/=3;}assert(reverseLastWins(a,n)==oracle(a,n));++c;}}std::mt19937 rng(42);for(int n=1;n<=513;++n)for(int p=0;p<40;++p){MatcherScratch b(n);for(int i=0;i<n;++i)b.data()[i]=p%3==0?rng():p%3==1?rng()%5:unsigned(n-i);assert(reverseLastWins(b.data(),n)==oracle(b.data(),n));++c;}printf("%d cases passed\n",c);}
