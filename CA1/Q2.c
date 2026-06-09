#include <stdio.h>      
#include <immintrin.h>  // For __mm128i
#include <stdint.h>     // For fixed-width types (int8_t, uint16_t, etc.)
#include <inttypes.h>   // For printf format specifiers (PRIu64, PRId64)

// Define a union to access the 128 bits in multiple ways
typedef union {
    __m128i  v;      // The 128-bit vector
    uint8_t   u8[16]; // 16 unsigned bytes
    int8_t    i8[16]; // 16 signed bytes
    uint16_t  u16[8]; // 8 unsigned words
    int16_t   i16[8]; // 8 signed words
    uint32_t  u32[4]; // 4 unsigned double words
    int32_t   i32[4]; // 4 signed double words
    uint64_t  u64[2]; // 2 unsigned quad words
    int64_t   i64[2]; // 2 signed quad words
} vec128_t;

/**
 * @brief Prints the contents of a 128-bit integer vector using a union.
 *
 * @param a The __mm128i vector to print.
 * @param type An integer code specifying the data type to print:
 * 0: u8, 1: i8, 2: u16, 3: i16, 4: u32, 5: i32, 6: u64, 7: i64
 */
void print_int_vector(__m128i a, unsigned char type)
{
    // Create an instance of the union and store the vector in it.
    // This single assignment makes the data accessible via all other members.
    vec128_t data;
    data.v = a;
    
    // Note: The _mm_storeu_si128 intrinsic is no longer needed,
    // as the compiler handles moving the vector from the register 
    // into the union's memory location (which is on the stack).

    int i; // Loop counter

    switch (type) {
        case 0: // u8
            printf("u8 (hex): ");
            for (i = 15; i >= 0; i--) {
                printf("0x%02hhx ", data.u8[i]);
            }
            printf("\n");
            break;

        case 1: // i8
            printf("i8 (hex): ");
            for (i = 15; i >= 0; i--) {
                printf("0x%02hhx ", data.u8[i]);
            }
            printf("\n");
            break;

        case 2: // u16
            printf("u16 (hex):");
            for (i = 7; i >= 0; i--) {
                printf("0x%04hx ", data.u16[i]);
            }
            printf("\n");
            break;

        case 3: // i16
            printf("i16 (hex):");
            for (i = 7; i >= 0; i--) {
                printf("0x%04hx ", data.u16[i]);
            }
            printf("\n");
            break;

        case 4: // u32
            printf("u32 (hex):");
            for (i = 3; i >= 0; i--) {
                printf("0x%08x ", data.u32[i]);
            }
            printf("\n");
            break;

        case 5: // i32
            printf("i32 (hex):");
            for (i = 3; i >= 0; i--) {
                printf("0x%08x ", data.u32[i]);
            }
            printf("\n");
            break;

        case 6: // u64
            printf("u64 (hex):");
            for (i = 1; i >= 0; i--) {
                printf("0x%016" PRIx64 " ", data.u64[i]);
            }
            printf("\n");
            break;

        case 7: // i64
            printf("i64 (hex):");
            for (i = 1; i >= 0; i--) {
                printf("0x%016" PRIx64 " ", data.u64[i]);
            }
            printf("\n");
            break;
            
        default:
            printf("Unknown type: %d\n", type);
            break;
    }
}



int main() {
    unsigned char intArray[16] = {
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF
    };

    // 2. Load the array from memory into a __m128i vector
    __m128i test_vec = _mm_loadu_si128((__m128i const*)intArray);

    // 3. Print the vector in all formats (now all hex)
    printf("--- Printing a test vector from intArray (All Hex) ---\n");
    print_int_vector(test_vec, 0); // u8
    print_int_vector(test_vec, 1); // i8
    print_int_vector(test_vec, 2); // u16
    print_int_vector(test_vec, 3); // i16
    print_int_vector(test_vec, 4); // u32
    print_int_vector(test_vec, 5); // i32
    print_int_vector(test_vec, 6); // u64
    print_int_vector(test_vec, 7); // i64
    return 0;
}