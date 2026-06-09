#include <iostream>
#include <cstring>
#include <cpuid.h>

using namespace std;

unsigned int eax,ebx,ecx,edx;

void _print_registers() {
    cout << hex;
    cout << "EAX: 0x" << eax << " EBX: 0x" << ebx << " ECX: 0x" << ecx << " EDX: 0x" << edx << endl;
    cout << dec;
}

string _bool_to_string(bool b) {
    return b ? "supported" : "not supported";
}

int main() {
    char cpuName[65] = {0}; 

    __cpuid(0x80000000, eax,ebx,ecx,edx);
    _print_registers();
    for (unsigned int i = 0; i < 3; i++) {
        __cpuid(0x80000002 + i, eax,ebx,ecx,edx);
        _print_registers();
        memcpy(cpuName + i * 16, &eax, 4);
        memcpy(cpuName + i * 16 + 4, &ebx, 4);
        memcpy(cpuName + i * 16 + 8, &ecx, 4);
        memcpy(cpuName + i * 16 + 12, &edx, 4);
    }
    cout << "CPU Name: " << cpuName << endl;

    __cpuid(1, eax, ebx, ecx, edx);
    _print_registers();
    unsigned int virtualCores = (ebx >> 16) & 0xFF; 
    cout << "Virtual cores per package: " << virtualCores << endl;

    __cpuid_count(0x4, 0x0, eax, ebx, ecx, edx);
    _print_registers();
    unsigned int physicalCores = ((eax >> 26) & 0x3F) + 1;
    cout << "Physical cores per package: " << physicalCores << endl;
    
    __cpuid(1, eax, ebx, ecx, edx);
    _print_registers();
    bool HyperThreadingSupported = (edx >> 28) & 1;
    string s = (HyperThreadingSupported) ? "Yes" : "No";
    cout << "Hyperthreading supported: " << s << endl;
    
    __get_cpuid(0x16, &eax, &ebx, &ecx, &edx);
    _print_registers();
    cout << "Max Frequency:  " << ebx << " MHz" << endl;
    
    for (int i = 0; i < 4; i++) {
        __get_cpuid_count(4, i, &eax, &ebx, &ecx, &edx);
        _print_registers();
        int cacheType = eax & 0x1F;
        string typeStr = (cacheType==0?"Null":cacheType==1?"Data":cacheType==2?"Instruction":"Unified");

        int ways = ((ebx >> 22) & 0x3FF) + 1;
        int partitions = ((ebx >> 12) & 0x3FF) + 1;
        int lineSize = (ebx & 0xFFF) + 1;
        int sets = ecx + 1;
        int cacheSize = ways * partitions * lineSize * sets;
        cout << typeStr << " cache: " << cacheSize/1024 << " KB" << endl;
    }
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        _print_registers();
        cout << "SSE: " << _bool_to_string(((edx >> 25) & 1)) << endl;
        cout << "SSE2: " << _bool_to_string(((edx >> 26) & 1)) << endl;
        cout << "SSE3: " << _bool_to_string(((ecx >> 0) & 1)) << endl;
        cout << "SSSE3: " << _bool_to_string(((ecx >> 9) & 1)) << endl;
        cout << "SSE4.1: " << _bool_to_string(((ecx >> 19) & 1)) << endl;
        cout << "SSE4.2: " << _bool_to_string(((ecx >> 20) & 1)) << endl;
        cout << "AVX: " << _bool_to_string(((ecx >> 28) & 1)) << endl;
    }
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        _print_registers();
        cout << "AVX2: " << _bool_to_string(((ebx >> 5) & 1)) << endl;
        cout << "AVX-512F: " << _bool_to_string(((ebx >> 16) & 1)) << endl;
        cout << "AVX-512DQ: " << _bool_to_string(((ebx >> 17) & 1)) << endl;
        cout << "AVX-512BW: " << _bool_to_string(((ebx >> 30) & 1)) << endl;
        cout << "AVX-512VL: " << _bool_to_string(((ebx >> 31) & 1)) << endl;
    }

    return 0;
}
