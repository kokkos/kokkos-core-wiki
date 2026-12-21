Known issues
############

.. role:: cpp(code)
    :language: cpp

``Windows.h`` header
====================

When using Kokkos on Windows a program or library might include `windows.h`. This is problematic as this header defines two macros with the names `min` and `max` unless `NOMINMAX` is defined previously.
The preprocessor replaces strings in the source code with the macros yielding an uninterpretable result and thus compilation fails.
Therefore, the header `Kokkos_Core.hpp` is protected against these macros, meaning they are undefined at the beginning and redefined at the end of the header file.
Even though definitions inside `Kokkos_Core.hpp` are protected against the macros, code outside is not.
Thus, it is on the user to deal with the macros being defined, either by defining `-DNOMINMAX` or `/DNOMINMAX` in the compile line (preferred) or by putting `()` around names that contain `min` or `max`.

CUDA
====

- With some MPI versions or when using a legacy NVIDIA GPU, the default allocation mechanism of Kokkos (from version 4.2 to 4.4) for
  `CudaSpace` can cause issues. For example, MPI may crash with illegal memory accesses, or Kokkos' initialization
  can report errors like:

  .. code-block::

     terminate called after throwing an instance of 'Kokkos::Experimental::CudaRawMemoryAllocationFailure'

  A fix is to disable asynchronous memory allocations by adding the following to CMake arguments:

  .. code-block::

     -DKokkos_ENABLE_IMPL_CUDA_MALLOC_ASYNC=OFF

  A technical explanation of why disabling this policy is helpful for making some MPI implementations work, especially in their low-level layers
  like UCX, is partly due to the fact that `cudaMallocAsync` uses `cudaMemPool_t,` and the default memory pool
  does not support interprocess communication (IPC) without tweaking (https://developer.nvidia.com/blog/using-cuda-stream-ordered-memory-allocator-part-2/#interprocess_communication_support).
  The user should set up the default memory pool to properly support IPC (https://developer.nvidia.com/blog/using-cuda-stream-ordered-memory-allocator-part-2/#library_composability).

  Therefore, from version 4.5, the default behavior for Kokkos is to preventively disable `cudaMallocAsync.`

- CUDA 11.0 through 11.2 are not compatible with glibc 2.34 librt stubs. That issue is related to how the CMake package handles linking with librt. For more information please look at issue `#7512 <https://github.com/kokkos/kokkos/issues/7512>`_.

- Building an application that uses Kokkos with Microsoft Visual Studio and the `Cuda` backend enabled, requires the use of the CMake language feature, see :ref:`keywords_enable_backend_specific_options`.

- Using `clang` version 17 and 18 with the `Cuda` backend enabled result in compile errors related to `__float128`. This originates from the definition in `<limits>` in libstdc++. For more details see `llvm/llvm-project#83918 <https://github.com/llvm/llvm-project/pull/83918>`_ and the linked issues.

HIP
===

- When using `HIPManagedSpace`, the memory migrates between the CPU and the GPU if:
   - the hardware supports it
   - the kernel was compiled to support page migration
   - the environment variable `HSA_XNACK` is set to 1

   See `here <https://docs.olcf.ornl.gov/systems/frontier_user_guide.html#enabling-gpu-page-migration>`_ for more explanation.

- Compatibility issue between HIP and gcc 8. You may encounter the following error:

  .. code-block::

     error: reference to __host__ function 'operator new' in __host__ __device__ function

  gcc 7, 9, and later do not have this issue.

- When compiling for architectures gfx10+ or gfx11+, the amd compiler can generate illegal instructions (https://github.com/ROCm/ROCm/issues/5826).
  A possible work around is to replace the ``-O0`` optimization flag with ``-Og``. This can be set via ``DCMAKE_CXX_FLAGS_DEBUG="-Og -g"`` (https://rocm.docs.amd.com/en/7.11.0-preview/about/release-notes.html#clang-illegal-instruction-error-on-radeon-gpus).

NextSilicon
===========

- The NextSilicon backend currently requires ``CMAKE_BUILD_TYPE=RelWithDebInfo``.
  Kokkos and all translation units that contain code to be offloaded to the
  accelerator should be compiled with this build type. Usually, this includes
  your Kokkos install and all of your application objects.

- The NextSilicon backend does not support ``long double`` in device code.
  ``long double`` remains supported in host code, but applications that use it
  in code compiled for offload may fail to compile or run correctly.

  If you see warnings related to ``long double`` and you are not actually using
  ``long double`` in device code, you can additionally supply:

  .. code-block:: sh

     -DCMAKE_CXX_FLAGS="-Wno-ns-unsupported-type"

  This option suppresses those warnings, but if your application uses
  ``long double`` in device code, you may still run into errors.

SYCL
====

- Compiling with debug symbols might result in compilation errors such as

  .. code-block:: console

     /usr/lib/../lib64/crti.o: in function `_init':
     /home/abuild/rpmbuild/BUILD/glibc-2.31/csu/../sysdeps/x86_64/crti.S:68:(.init+0x7): relocation truncated to fit: R_X86_64_REX_GOTPCRELX against undefined symbol `__gmon_start__'
     /tmp/icpx-7201809d34/KokkosKernels_EagerInitialize-d3f517.o: in function `KokkosKernels::eager_initialize()':
     /tmp/Trilinos/packages/kokkos-kernels/common/src/KokkosKernels_EagerInitialize.cpp:33:(.text+0x34): relocation truncated to fit: R_X86_64_REX_GOTPCRELX against symbol `typeinfo for std::runtime_error@@GLIBCXX_3.4' defined in .data.rel.ro section in /opt/aurora/24.347.0/spack/unified/0.9.2/install/linux-sles15-x86_64/gcc-13.3.0/gcc-13.3.0-4enwbrb/lib/gcc/x86_64-pc-linux-gnu/13.3.0/../../../../lib64/libstdc++.so
     /tmp/Trilinos/packages/kokkos-kernels/common/src/KokkosKernels_EagerInitialize.cpp:33:(.text+0x3b): relocation truncated to fit: R_X86_64_REX_GOTPCRELX against symbol `std::runtime_error::~runtime_error()@@GLIBCXX_3.4' defined in .text section in /opt/aurora/24.347.0/spack/unified/0.9.2/install/linux-sles15-x86_64/gcc-13.3.0/gcc-13.3.0-4enwbrb/lib/gcc/x86_64-pc-linux-gnu/13.3.0/../../../../lib64/libstdc++.so
     /tmp/icpx-7201809d34/KokkosKernels_EagerInitialize-d3f517.o: in function `sycl::_V1::detail::(anonymous namespace)::__sycl_device_global_registration::__sycl_device_global_registration()':
     /tmp/icpx-f67500da4c/KokkosKernels_EagerInitialize-footer-f7ef7c.h:6:(.text.startup+0x4): relocation truncated to fit: R_X86_64_PC32 against `.bss'
     /tmp/icpx-7201809d34/KokkosKernels_EagerInitialize-d3f517.o: in function `std::_Rb_tree_header::_Rb_tree_header()':
     /opt/aurora/24.347.0/spack/unified/0.9.2/install/linux-sles15-x86_64/gcc-13.3.0/gcc-13.3.0-4enwbrb/lib/gcc/x86_64-pc-linux-gnu/13.3.0/../../../../include/c++/13.3.0/bits/stl_tree.h:175:(.text.startup+0x29): relocation truncated to fit: R_X86_64_PC32 against `.bss'
     /opt/aurora/24.347.0/spack/unified/0.9.2/install/linux-sles15-x86_64/gcc-13.3.0/gcc-13.3.0-4enwbrb/lib/gcc/x86_64-pc-linux-gnu/13.3.0/../../../../include/c++/13.3.0/bits/stl_tree.h:210:(.text.startup+0x54): additional relocation overflows omitted from the output
     packages/kokkos-kernels/libkokkoskernels.so.16.2.0: PC-relative offset overflow in PLT entry for `_ZN10KokkosBlas4Impl15Nrm2_MV_FunctorIN6Kokkos4SYCLENS2_4ViewIPdJNS2_18SYCLDeviceUSMSpaceEEEENS4_IPPKdJNS2_10LayoutLeftENS2_6DeviceIS3_S6_EENS2_12MemoryTraitsILj1EEEEEElED2Ev'

  This is fixed by adding ``-flink-huge-device-code``, also see https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2025-2/flink-huge-device-code.html, to the link line for the respective target, e.g.,

  .. code-block:: console
    
     cmake -D CMAKE_EXE_LINKER_FLAGS="-fsycl -flink-huge-device-code"

  for executables.

- Several of the Kokkos algorithm functions use third-party libraries like oneDPL.
  When using these, Kokkos doesn't control the kernel launch and thus the user has to make sure that all arguments
  that are forwarded to the TPL satisfy the sycl::is_device_copyable trait to avoid compiler errors. This holds true in particular
  for comparators used with Kokkos::sort in Kokkos versions prior to 4.7 and oneDPL versions prior to 2022.8.0.
  The best advice to give is to make sure the respective parameters are trivially-copyable, e.g., by using raw pointers instead of Kokkos::Views.
  If that's not possible and the oneDPL version is at least 2022.8.0, specializing sycl::is_device_copyable provides another workaround.

  .. code-block:: cpp

     MyComparator my_comparator;
     Kokkos::sort(exec, values, my_comparator);

  would give errors similar to

  .. code-block:: console

     /usr/bin/compiler/../../include/sycl/types.hpp:2572:17: error: static assertion failed due to requirement 'is_device_copyable_v<(lambda at /usr/include/oneapi/dpl/pstl/hetero/dpcpp/parallel_backend_sycl.h:1816:20)> || detail::IsDeprecatedDeviceCopyable<(lambda at /usr/include/oneapi/dpl/pstl/hetero/dpcpp/parallel_backend_sycl.h:1816:20), void>::value': The specified type is not device copyable
      2572 |   static_assert(is_device_copyable_v<FieldT> ||
           |                 ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
      2573 |                     detail::IsDeprecatedDeviceCopyable<FieldT>::value,
           |                     ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
      /usr/bin/compiler/../../include/sycl/types.hpp:2605:7: note: in instantiation of template class 'sycl::detail::CheckFieldsAreDeviceCopyable<(lambda at /usr/include/oneapi/dpl/pstl/hetero/dpcpp/parallel_backend_sycl.h:1578:83), 4>' requested here
      2605 |     : CheckFieldsAreDeviceCopyable<FuncT, __builtin_num_fields(FuncT)>,
           |       ^
     /usr/bin/compiler/../../include/sycl/types.hpp:2613:7: note: in instantiation of template class 'sycl::detail::CheckDeviceCopyable<(lambda at /usr/include/oneapi/dpl/pstl/hetero/dpcpp/parallel_backend_sycl.h:1578:83)>' requested here
      2613 |     : CheckDeviceCopyable<KernelType> {};
           |       ^
     /usr/bin/compiler/../../include/sycl/handler.hpp:1652:5: note: in instantiation of template class 'sycl::detail::CheckDeviceCopyable<sycl::detail::RoundedRangeKernel<sycl::item<1, true>, 1, (lambda at /usr/include/oneapi/dpl/pstl/hetero/dpcpp/parallel_backend_sycl.h:1578:83)>>' requested here
      1652 |     detail::CheckDeviceCopyable<KernelType>();
           |     ^
     /usr/bin/compiler/../../include/sycl/handler.hpp:1694:5: note: in instantiation of function template specialization 'sycl::handler::unpack<sycl::detail::RoundedRangeKernel<sycl::item<1, true>, 1, (lambda at /usr/include/oneapi/dpl/pstl/hetero/dpcpp/parallel_backend_sycl.h:1578:83)>, sycl::detail::RoundedRangeKernel<sycl::item<1, true>, 1, (lambda at /usr/include/oneapi/dpl/pstl/hetero/dpcpp/parallel_backend_sycl.h:1578:83)>, sycl::ext::oneapi::experimental::properties<std::tuple<>>, false, (lambda at /usr/bin/compiler/../../include/sycl/handler.hpp:1697:21)>' requested here
      1694 |     unpack<KernelName, KernelType, PropertiesT,
           |     ^
     /usr/bin/compiler/../../include/sycl/handler.hpp:1293:7: note: in instantiation of function template specialization 'sycl::handler::kernel_parallel_for_wrapper<sycl::detail::RoundedRangeKernel<sycl::item<1, true>, 1, (lambda at /usr/include/oneapi/dpl/pstl/hetero/dpcpp/parallel_backend_sycl.h:1578:83)>, sycl::item<1, true>, sycl::detail::RoundedRangeKernel<sycl::item<1, true>, 1, (lambda at /usr/include/oneapi/dpl/pstl/hetero/dpcpp/parallel_backend_sycl.h:1578:83)>, sycl::ext::oneapi::experimental::properties<std::tuple<>>>' requested here
      1293 |       kernel_parallel_for_wrapper<KName, TransformedArgType, decltype(Wrapper),
           |       ^
     /usr/bin/compiler/../../include/sycl/handler.hpp:2332:5: note: (skipping 7 contexts in backtrace; use -ftemplate-backtrace-limit=0 to see all)
      2332 |     parallel_for_lambda_impl<KernelName, KernelType, 1, PropertiesT>(
           |     ^
     [...]

  this is fixed by

  .. code-block:: cpp

    struct sycl::is_device_copyable<MyComparator>
      : std::true_type {};

.. _known-issues-sycl-abort:

- When calling :cpp:func:`abort` from a parallel region with the SYCL backend
  and ``NDEBUG`` is defined, the function does **not** cause abnormal
  termination. Instead, it prints to the standard output stream and continues
  program execution. Note that ``NDEBUG`` is typically defined for ``CMake``'s
  ``RelWithDebInfo`` and ``Release`` build types, but not for ``Debug``.

Cray Clang with HIP
===================

Compiling for the HIP backend with Cray Clang may produce incorrect code for Kokkos reductions.
This has been observed with Cray Clang 19 and 20 (see issue `#9476 <https://github.com/kokkos/kokkos/issues/9476>`_).
To check whether the problem actually comes from the Cray enhancements, you can add ``-fno-cray`` to the compiler flags to fall back to the base Clang/LLVM behavior.
Support for the HPE Cray Programming Environment is approaching end of life, see this `HPE community post <https://community.hpe.com/t5/high-performance-computing/when-software-moves-faster-than-supercomputers/td-p/7271549>`_.
If you can switch to a different compiler, we recommend building with ``hipcc`` instead.

Mathematical functions
======================

- Compatibility issue with using-directives and mathematical functions:

.. code-block:: cpp

    #include <Kokkos_Core.hpp>
    
    using namespace Kokkos;  // avoid using-directives

    KOKKOS_FUNCTION void do_math() {
      auto sqrt5 = sqrt(5);  // error: ambiguous ::sqrt or Kokkos::sqrt?
    }


.. _Compatibility: ./ProgrammingGuide/Compatibility.html

.. |Compatibility| replace:: Kokkos compatibility guidelines

The using-directive ``using namespace Kokkos;`` is highly discouraged (see
|Compatibility|_) and will cause compilation errors in presence of unqualified
calls to mathematical functions.  Instead, prefer explicit qualification
``Kokkos::sqrt`` or an using-declaration ``using Kokkos::sqrt;`` at local
scope.

Mathematical constants and numeric traits
==========================================

- Avoid passing mathematical constants or numeric traits by reference or taking
  their address in device code. It is not supported by some toolchains, hence
  not portable.

.. code-block:: cpp

    #include <Kokkos_Core.hpp>

    KOKKOS_FUNCTION void do_math() {
      // complex constructor takes scalar arguments by reference!
      Kokkos::complex z1(Kokkos::numbers::pi);
      // error: identifier "Kokkos::numbers::pi" is undefined in device code

      // 1*pi and +pi are temporaries
      Kokkos::complex z2(1 * Kokkos::numbers::pi);  // OK
      Kokkos::complex z2b(+Kokkos::numbers::pi);    // OK

      // copy into a local variable
      auto pi = Kokkos::numbers::pi;
      Kokkos::complex z3(pi);  // OK
    }

The same applies to numeric traits, e.g. ``Kokkos::infinity_v<float>``.
