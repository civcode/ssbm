#ifndef SSBM_ALIGNED_BUFFER_H
#define SSBM_ALIGNED_BUFFER_H

/* 64-byte-aligned scratch buffer for the SIMD kernel accumulators.
 * The AVX2/AVX-512 kernels use 32/64-byte aligned loads/stores on the
 * accumulator arrays, which std::vector (16-byte alignment) does not
 * guarantee. The old SSE2 code already assumed at least 16-byte alignment
 * of these buffers (de-facto malloc alignment); this makes it explicit. */

#include <cstddef>
#include <cstdlib>
#include <new>

template <typename T>
class AlignedBuffer
{
	std::size_t n_;
	T* p_;

public:
	explicit AlignedBuffer(std::size_t n) : n_(n)
	{
		std::size_t bytes = n * sizeof(T);
		bytes = (bytes + 63) & ~(std::size_t)63;
		void* p = nullptr;
		/* posix_memalign: available since C++14 (std::aligned_alloc needs C++17) */
		if (posix_memalign(&p, 64, bytes) != 0)
		{
			throw std::bad_alloc();
		}
		p_ = static_cast<T*>(p);
	}
	~AlignedBuffer() { std::free(p_); }

	AlignedBuffer(const AlignedBuffer&) = delete;
	AlignedBuffer& operator=(const AlignedBuffer&) = delete;

	T* data() const { return p_; }
	std::size_t size() const { return n_; }
};

#endif // SSBM_ALIGNED_BUFFER_H
