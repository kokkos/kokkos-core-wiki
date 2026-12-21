.. include:: ../mydefs.rst

Configuration Guide
###################

.. note::
   The ``ccmake`` graphical user interface offers a convenient way to explore
   available CMake options and their current values. It may be more up to date
   with the Kokkos version that you are using.
   **A word of warning:** variables with names containing ``IMPL`` are private
   implementation details. Avoid modifying these unless you have a deep
   understanding of their implications and are aware that they might change
   without notice.


This page is organized in four sections:

- :ref:`keywords_backends`
- :ref:`keywords_enable_options`
- :ref:`keywords_tpls`
- :ref:`keywords_arch`

.. _keywords_backends:

Backend selection
=================

**Default State:**
All backends are disabled by default.  This ensures you explicitly choose the
backends you need for your specific hardware setup.
If no backend is enabled explicitly, the Serial backend will be enabled.

**Enabling Backends:**
You can enable backends by configuring with ``-DKokkos_ENABLE_<BACKEND>=ON``
flag, where ``<BACKEND>`` is replaced with the specific backend you want to
enable (e.g. ``-DKokkos_ENABLE_CUDA=ON`` for CUDA).

**Restrictions:**
  Mutual Exclusion: You can only have one device backend (e.g., CUDA, HIP,
  SYCL) and one host parallel backend (e.g., OpenMP, C++ Threads) enabled at
  the same time. This is because these backends manage parallelism in
  potentially conflicting ways.

  Host Backend Requirement: At least one host backend must always be enabled.
  This is because Kokkos code execution typically starts on the host (CPU)
  before potentially being offloaded to devices (GPUs, accelerators). If you
  don't explicitly enable a host backend, Kokkos will automatically enable the
  Serial backend, which provides a sequential execution model.

Serial backend
--------------

.. list-table::
    :widths: 25 65
    :header-rows: 1
    :align: left

    * -
      - Description/info

    * - ``Kokkos_ENABLE_SERIAL``
      - To build the Serial backend targeting CPUs

Host parallel backends
----------------------

.. list-table::
    :widths: 25 65
    :header-rows: 1
    :align: left

    * -
      - Description/info

    * - ``Kokkos_ENABLE_OPENMP``
      - To build the OpenMP backend targeting CPUs

    * - ``Kokkos_ENABLE_THREADS``
      - To build the C++ Threads backend

    * - ``Kokkos_ENABLE_HPX``
      - :red:`[Experimental]` To build the HPX backend

Device backends
---------------

.. list-table::
    :widths: 25 65
    :header-rows: 1
    :align: left

    * -
      - Description/info

    * - ``Kokkos_ENABLE_CUDA``
      - To build the CUDA backend targeting NVIDIA GPUs

    * - ``Kokkos_ENABLE_HIP``
      - To build the HIP backend targeting AMD GPUs

    * - ``Kokkos_ENABLE_SYCL``
      - To build the SYCL backend targeting Intel GPUs

    * - ``Kokkos_ENABLE_OPENACC``
      - :red:`[Experimental]` To build the OpenACC backend for offloading to accelerator devices

    * - ``Kokkos_ENABLE_NEXTSILICON``
      - :red:`[Experimental]` To build the NextSilicon backend (since Kokkos 5.3).
        Use
        ``-DCMAKE_TOOLCHAIN_FILE=$NEXT_HOME/share/cmake/Modules/next-toolchain.cmake``
        to select the NextSilicon toolchain file provided by the NextSilicon
        installation. If ``NEXT_HOME`` is not set, source
        ``NEXT_INSTALLATION_DIR/etc/profile.d/nextsilicon.sh`` or provide the
        path directly. See :doc:`known issues <../known-issues>` for current
        limitations.


.. _keywords_enable_options:

Options
=======

General options
---------------

.. list-table::
    :widths: 25 65 35
    :header-rows: 1
    :align: left

    * -
      - Description/info
      - Default

    * * ``Kokkos_ENABLE_BENCHMARKS``
      * Build benchmarks
      * ``OFF``

    * * ``Kokkos_ENABLE_EXAMPLES``
      * Build examples
      * ``OFF``

    * * ``Kokkos_ENABLE_TESTS``
      * Build tests
      * ``OFF``

    * * ``Kokkos_ENABLE_DEPRECATED_CODE_3``
      * Enable code that has been deprecated in the Kokkos 3.x series :red:`[Removed in 4.3]`
      * ``OFF``

    * * ``Kokkos_ENABLE_DEPRECATED_CODE_4``
      * Enable code that has been deprecated in the Kokkos 4.x series :red:`[Removed in 5.3]`
      * ``OFF``

    * * ``Kokkos_ENABLE_DEPRECATED_CODE_5``
      * Enable code that has been deprecated in the Kokkos 5.x series
      * ``ON``

    * * ``Kokkos_ENABLE_DEPRECATION_WARNINGS``
      * Whether to raise warnings at compile time when using deprecated Kokkos code
      * ``ON``

    * * ``Kokkos_ENABLE_TUNING``
      * Create bindings for tuning tools
      * ``OFF``

    * * ``Kokkos_ENABLE_AGGRESSIVE_VECTORIZATION``
      * Aggressively vectorize loops
      * ``OFF``

.. _debugging:

Debugging
---------

Debug behavior in Kokkos is both affected by the build type and additional debug CMake options:

CMake build type and compiler flags:
   * ``CMAKE_BUILD_TYPE=Debug``: Commonly enables flags for debug symbols (``-g``) without specifying optimization flags. Enables ``Kokkos_ENABLE_DEBUG`` by default. Enables ``KOKKOS_ASSERT``.

   * ``CMAKE_BUILD_TYPE=RelWithDebInfo``: Commonly enables flags for debug symbols (``-g``) with optimization flags (``-O2``).

   **NVCC Specifics:** To get full device debug symbols, you must manually add
    * ``CMAKE_CXX_FLAGS="-G"`` use ``nvcc_wrapper`` as ``CMAKE_CXX_COMPILER``.
    * If building with ``Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE=ON``, specify ``CMAKE_CUDA_FLAGS="-G"`` instead.

   .. warning:: ``-G`` disables nearly all GPU optimizations and will significantly slow down your kernels.


The following options allow to toggle specific debugging features regardless of the build type.

.. list-table::
    :widths: 25 65 35
    :header-rows: 1
    :align: left

    * -
      - Description/info
      - Default

    * * ``Kokkos_ENABLE_DEBUG``
      * Activate extra debug features such as ``KOKKOS_ASSERT`` - may increase compile times. Adds ``-lineinfo`` to the compiler flags when compiling with ``nvcc``.
      * ``ON`` if ``CMAKE_BUILD_TYPE`` is ``Debug``, ``OFF`` otherwise

    * * ``Kokkos_ENABLE_DEBUG_BOUNDS_CHECK``
      * Use bounds checking - will increase runtime. Implies synchronization after every kernel with the CUDA or HIP backend
      * ``OFF``

    * * ``Kokkos_ENABLE_DEBUG_DUALVIEW_MODIFY_CHECK`` :red:`[Deprecated since 4.7]`
      * Debug check on dual views
      * (see below [#dual_view_modify_check]_)

Also, see the :ref:`FAQ <setup-debug-build>` for recommended "Full debug" or "Fast debug" configurations.

.. [#dual_view_modify_check] ``Kokkos_ENABLE_DEBUG_DUALVIEW_MODIFY_CHECK`` default value is:
  
  * ``ON`` if ``CMAKE_BUILD_TYPE`` is ``Debug``, ``OFF`` otherwise (until Kokkos 4.7)
  * always ``ON`` (since Kokkos 4.7)

.. _keywords_enable_backend_specific_options:

Backend-specific options
------------------------
.. list-table::
    :widths: 25 65 35
    :header-rows: 1
    :align: left

    * -
      - Description/info
      - Default

    * * ``Kokkos_ENABLE_CUDA_CONSTEXPR``
      * Activate experimental relaxed constexpr functions
      * ``OFF``

    * * ``Kokkos_ENABLE_CUDA_LAMBDA`` :red:`[Deprecated since 4.1]`
      * Activate experimental lambda features
      * (see below [#cuda_lambda]_)

    * * ``Kokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE``
      * Enable relocatable device code (RDC) for CUDA [#rdc_with_shared_libs]_
      * ``OFF``

    * * ``Kokkos_ENABLE_CUDA_UVM`` :red:`[Deprecated since 4.0]` see `Transition to alternatives <../usecases/Moving_from_EnableUVM_to_SharedSpace.html>`_
      * Use unified memory (UM) by default for CUDA
      * ``OFF``

    * * ``Kokkos_ENABLE_IMPL_CUDA_MALLOC_ASYNC``
      * Use ``cudaMallocAsync`` (requires CUDA Toolkit version 11.2 or higher). This
	optimization may improve performance in applications with multiple CUDA streams per device, but it
	is known to be incompatible with MPI distributions built on older versions of UCX
	and many Cray MPICH instances. See `known issues <../known-issues.html#cuda>`_.
      * (see below [#cuda_malloc_async]_)

    * * ``Kokkos_ENABLE_HIP_MULTIPLE_KERNEL_INSTANTIATIONS``
      * Instantiate multiple kernels at compile time - improve performance but increase compile time
      * ``OFF``

    * * ``Kokkos_ENABLE_HIP_RELOCATABLE_DEVICE_CODE``
      * Enable relocatable device code (RDC) for HIP [#rdc_with_shared_libs]_
      * ``OFF``

    * * ``Kokkos_ENABLE_SYCL_RELOCATABLE_DEVICE_CODE``
      * Enable relocatable device code (RDC) for SYCL [#rdc_with_shared_libs]_ (since Kokkos 4.5)
      * ``OFF``

    * * ``Kokkos_ENABLE_ATOMICS_BYPASS``
      * Disable atomics when no host parallel nor device backend is enabled for Serial only builds (since Kokkos 4.3)
      * ``OFF``

    * * ``Kokkos_ENABLE_IMPL_HPX_ASYNC_DISPATCH``
      * Enable asynchronous dispatch for the HPX backend
      * ``ON``

    * * ``Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE``
      * Build with the CMake language feature (CUDA or HIP only) [#cmake_language]_
      * ``OFF``

    * * ``Kokkos_ENABLE_MULTIPLE_CMAKE_LANGUAGES``
      * Make Kokkos installation usable in CXX and backend-compatible languages (CUDA or HIP) [#multiple_languages]_ (since Kokkos 5.0)
      * ``OFF``


.. [#cuda_lambda] ``Kokkos_ENABLE_CUDA_LAMBDA`` default value is ``OFF`` until 3.7 and ``ON`` since 4.0

.. [#cuda_malloc_async] ``Kokkos_ENABLE_IMPL_CUDA_MALLOC_ASYNC`` default value is ``OFF`` except in 4.2, 4.3, and 4.4

.. [#rdc_with_shared_libs] ``Kokkos_ENABLE_<CUDA/HIP/SYCL>_RELOCATABLE_DEVICE_CODE`` requires a static library build.
  RDC is not compatible with shared libraries. Therefore, this option can only be enabled when the ``BUILD_SHARED_LIBS`` variable is false.

.. [#cmake_language] ``Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE`` Building with the CMake language feature can cause problems in downstream libraries/applications.
  CMake uses the file endings to determine the language a file should be compiled with. Since Kokkos files are named ``.cpp`` and ``.hpp``, they are associated with ``CXX`` in CMake.
  This implies that source and header files that use Kokkos might need to be redefined to be treated as another language. Otherwise, the language is detected based on the file endings. This might lead to files not being able to compile (e.g. using Kokkos in a ``.cpp`` file instead of a ``.cu`` file leads to CMake detecting ``CXX`` instead of ``CUDA``).
  Without specifying the language the compilation might fail depending on the capabilities of the ``CXX`` compiler to compile device code.
  Furthermore, the architecture needs to be specified for every target in accordance with what ``Kokkos_ARCH_<...>`` is set and not with ``CMAKE_<LANG>_ARCHITECTURES``. This also implies only one architecture can be active.

  An example for marking the files accordingly can be found in ``example/build_cmake_installed_kk_as_language``.

.. [#multiple_languages] ``Kokkos_ENABLE_MULTIPLE_CMAKE_LANGUAGES`` This option allows to use one installed Kokkos library in multiple CMake languages (``CXX`` and the language of the respective backend (``CUDA`` or ``HIP``)).
  With this option enabled, Kokkos will use its compiler launcher script to redirect the ``CXX`` compiler unless the ``separable_compilation`` component is requested.
  With the ``separable_compilation`` component, targets/projects/directories that link to Kokkos need to be marked manually via the CMake function ``kokkos_compilation``.
  Since Kokkos is limited to a single architecture, the ``CMAKE_<LANG>_ARCHITECTURES`` must correspond to the architecture enabled in Kokkos.

  An example for using Kokkos with multiple languages can be found in ``example/build_cmake_installed_multilanguage``.

Development
-----------
These are intended for developers of Kokkos.  If you are a user, you probably
should not be setting these.

.. list-table::
    :widths: 25 65 35
    :header-rows: 1
    :align: left

    * -
      - Description/info
      - Default

    * * ``Kokkos_ENABLE_COMPILER_WARNINGS``
      * Print all compiler warnings
      * ``OFF``

    * * ``Kokkos_ENABLE_HEADER_SELF_CONTAINMENT_TESTS``
      * Check that headers are self-contained
      * ``OFF``

    * * ``Kokkos_ENABLE_LARGE_MEM_TESTS``
      * Perform extra large memory tests
      * ``OFF``

.. _keywords_tpls:

Third-Party Libraries (TPLs)
============================

The following options control enabling TPLs:

.. list-table::
    :widths: 30 40 10 20
    :header-rows: 1
    :align: left

    * -
      - Description/info
      - Default
      - Notes

    * * ``Kokkos_ENABLE_HWLOC``
      * Whether to enable the HWLOC library
      * ``OFF``
      *
    * * ``Kokkos_ENABLE_LIBDL``
      * Whether to enable the LIBDL library
      * ``ON``
      *
    * * ``Kokkos_ENABLE_LIBQUADMATH``
      * Whether to enable support for 128-bit floating-point types via GCC's Quad-Precision Math Library 
      * ``OFF``
      *
    * * ``Kokkos_ENABLE_ONEDPL``
      * Whether to enable the oneDPL library when using the SYCL backend
      * ``ON``
      *
    * * ``Kokkos_ENABLE_ROCTHRUST``
      * Whether to enable the rocThrust library when using the HIP backend
      * ``ON``
      * (since Kokkos 4.3)

The following options control finding and configuring non-CMake TPLs:

.. list-table::
    :widths: 35 45 20
    :header-rows: 1
    :align: left

    * -
      - Description/info
      - Default

    * * ``Kokkos_CUDA_DIR`` or ``CUDA_ROOT``
      * Location of CUDA install prefix for libraries
      * PATH Default:

    * * ``Kokkos_HWLOC_DIR`` or ``HWLOC_ROOT``
      * Location of HWLOC install prefix
      * PATH Default:

    * * ``Kokkos_LIBDL_DIR`` or ``LIBDL_ROOT``
      * Location of LIBDL install prefix
      * PATH Default:

The following options control ``find_package`` paths for CMake-based TPLs:

.. list-table::
    :widths: 35 60 25
    :header-rows: 1
    :align: left

    * -
      - Description/info
      - Default

    * * ``HPX_DIR`` or ``HPX_ROOT``
      * Location of HPX prefix (ROOT) or CMake config file (DIR)
      * PATH Default:

.. _keywords_arch:

Architectures
=============

CPU architectures
-----------------

Kokkos does not automatically add or need compiler flags to optimize for a specific CPU architecture.
Nevertheless, targeting a specific architecture allows the compiler to use SIMD instructions on the CPU.
When compiling on the machine that the code also runs on, the easiest way to get the CPU code optimized is using the native option.

.. list-table::
    :widths: 25 75
    :header-rows: 1
    :align: left

    * -
      - Description/info

    * - ``Kokkos_ARCH_NATIVE``
      - Target the architecture of the compiling CPU (``-march=native``)

If cross-compiling, or if you want to be specific, the CPU architecture can be passed to Kokkos manually. For the available architectures see the following list.

.. list-table:: AMD CPU architectures
    :widths: 30 30 30 30
    :header-rows: 1
    :align: left

    * - CMake keyword
      - Architecture/Instruction set
      - Examples
      - Notes

    * - ``Kokkos_ARCH_ZEN5``
      - Zen 5/amd64
      -
      - (since Kokkos 4.7)

    * - ``Kokkos_ARCH_ZEN4``
      - Zen 4/amd64
      - Epyc Genoa @ LLNL El Capitan
      - (since Kokkos 4.6)

    * - ``Kokkos_ARCH_ZEN3``
      - Zen 3/amd64
      - Epyc 7713 @ ORNL Frontier
      -

    * - ``Kokkos_ARCH_ZEN2``
      - Zen 2/amd64
      - Epyc 7742 @ NOAA
      -

    * - ``Kokkos_ARCH_ZEN``
      - Zen/amd64
      - Epyc @ ANL Selene
      -

    * - ``Kokkos_ARCH_AMDAVX``
      - Bullozer/amd64
      -
      -

.. list-table:: ARM CPU architectures
    :widths: 30 30 30 30
    :header-rows: 1
    :align: left

    * - CMake keyword
      - Architecture/Instruction set
      - Examples
      - Notes

    * - ``Kokkos_ARCH_ARMV9_VERA``
      - ARMv9.2-A/A64
      - Vera CPUs @ LANL Vision
      - (since Kokkos 5.3)

    * - ``Kokkos_ARCH_ARMV9_GRACE``
      - ARMv9-A/A64/neoverse-v2
      - GH200 @ CSCS ALPS
      - (since Kokkos 4.4.1)

    * - ``Kokkos_ARCH_ARMV84_SVE``
      - ARMv8.4-A+sve/A64
      - Rhea1 @ JSC JUPITER
      - (since Kokkos 4.7)

    * - ``Kokkos_ARCH_ARMV84``
      - ARMv8.4-A/A64
      - Apple M1 CPU
      - (since Kokkos 4.7)

    * - ``Kokkos_ARCH_A64FX``
      - ARMv8.2/A64
      - A64FX @ Fugaku
      -

    * - ``Kokkos_ARCH_ARMV8_THUNDERX2``
      - ARMv8/A64
      - ThunderX2 @ SNL Astra
        ThunderX2 @ CEA BullSequana
      -

    * - ``Kokkos_ARCH_ARMV81``
      - ARMv8.1/A64,A32
      -
      -

    * - ``Kokkos_ARCH_ARMV8_THUNDERX``
      - ARMv8/A64
      -
      -

    * - ``Kokkos_ARCH_ARMV80``
      - ARMv8.0/A64,A32
      -
      -

.. list-table:: IBM CPU architectures
    :widths: 30 30 30
    :header-rows: 1
    :align: left

    * - CMake keyword
      - Architecture/Instruction set
      - Examples

    * - ``Kokkos_ARCH_POWER9``
      - Power9/Power ISA
      - POWER9 @ ORNL Summit
        POWER9 @ LLNL Sierra

    * - ``Kokkos_ARCH_POWER8``
      - Power8/Power ISA
      -

.. list-table:: Intel CPU architectures
    :widths: 30 30 30
    :header-rows: 1
    :align: left

    * - CMake keyword
      - Architecture/Instruction set
      - Examples

    * - ``Kokkos_ARCH_SPR``
      - Sapphire Rapids/x86-64
      - Xeon 9470C @ ANL Aurora
        Xeon @ LANL Crossroads

    * - ``Kokkos_ARCH_ICX``
      - Icelake/x86-64
      -

    * - ``Kokkos_ARCH_SKX``
      - Skylake/x86-64
      - 6130 @ OSU Pete

    * - ``Kokkos_ARCH_HSW``
      - Haswell/x86-64
      - 2680v3 @ NASA Pleiades

    * - ``Kokkos_ARCH_BDW``
      - Broadwell/x86-64
      - 2680v4 @ NASA Pleiades

    * - ``Kokkos_ARCH_KNL``
      - Knights Landing/x86-64
      - 31S1P @ Tianhe-2

    * - ``Kokkos_ARCH_KNC``
      - Knights Corner/x86-64
      -

    * - ``Kokkos_ARCH_SNB``
      - Sandy Bridge/x86-64
      -

.. list-table:: RISC-V CPU architectures
    :widths: 30 30 30 30
    :header-rows: 1
    :align: left

    * - CMake keyword
      - Architecture/Instruction set
      - Examples
      - Notes

    * - ``Kokkos_ARCH_RISCV_RVA22V``
      - RVA22V/RISC-V ISA
      - SpacemiT K1
      - (since Kokkos 5.0)

    * - ``Kokkos_ARCH_RISCV_SG2042``
      - SG2042/RISC-V ISA
      - Milk-V Pioneer
      - (since Kokkos 5.0)

    * - ``Kokkos_ARCH_RISCV_U74MC``
      - U74MC/RISC-V ISA
      - SiFive Unmatched
      - (since Kokkos 5.0)

GPU Architectures
-----------------

NVIDIA GPUs
~~~~~~~~~~~

The Kokkos naming convention is to aggregate the eponym of the Nvidia GPU
microarchitecture and the associated CUDA Compute Capability.

``Kokkos_ARCH_<MICROARCHITECTURE><COMPUTE_CAPABILITY>``

If the CUDA backend is enabled and no NVIDIA GPU architecture is specified,
Kokkos will attempt to autodetect the architecture flag at configuration time.

.. list-table::
    :widths: 20 15 15 25 30
    :header-rows: 1
    :align: left

    * - **NVIDIA GPUs**
      - Architecture
      - Compute Capability
      - Models
      - Notes

    * * ``Kokkos_ARCH_RUBIN107``
      * Rubin
      * 10.7
      * R100
      * (since Kokkos 5.3)

    * * ``Kokkos_ARCH_BLACKWELL121``
      * Blackwell
      * 12.1
      * DGX Spark
      * (since Kokkos 5.1)

    * * ``Kokkos_ARCH_BLACKWELL120``
      * Blackwell
      * 12.0
      * RTX 5080
      * (since Kokkos 4.7)

    * * ``Kokkos_ARCH_BLACKWELL103``
      * Blackwell
      * 10.3
      * B300
      * (since Kokkos 5.1)

    * * ``Kokkos_ARCH_BLACKWELL100``
      * Blackwell
      * 10.0
      * B200, B100
      * (since Kokkos 4.7)

    * * ``Kokkos_ARCH_HOPPER90``
      * Hopper
      * 9.0
      * H100
      * (since Kokkos 4.0)

    * * ``Kokkos_ARCH_ADA89``
      * Ada Lovelace
      * 8.9
      * L4, L40
      * (since Kokkos 4.1)

    * * ``Kokkos_ARCH_AMPERE87``
      * Ampere
      * 8.7
      * Jetson Orin
      * (since Kokkos 4.7)

    * * ``Kokkos_ARCH_AMPERE86``
      * Ampere
      * 8.6
      * A40, A10, A16, A2
      *

    * * ``Kokkos_ARCH_AMPERE80``
      * Ampere
      * 8.0
      * A100, A30
      *

    * * ``Kokkos_ARCH_TURING75``
      * Turing
      * 7.5
      * T4
      *

    * * ``Kokkos_ARCH_VOLTA72``
      * Volta
      * 7.2
      *
      *

    * * ``Kokkos_ARCH_VOLTA70``
      * Volta
      * 7.0
      * V100
      *

    * * ``Kokkos_ARCH_PASCAL61``
      * Pascal
      * 6.1
      * P40, P4
      *

    * * ``Kokkos_ARCH_PASCAL60``
      * Pascal
      * 6.0
      * P100
      *

    * * ``Kokkos_ARCH_MAXWELL53``
      * Maxwell
      * 5.3
      *
      *

    * * ``Kokkos_ARCH_MAXWELL52``
      * Maxwell
      * 5.2
      * M60, M40
      *

    * * ``Kokkos_ARCH_MAXWELL50``
      * Maxwell
      * 5.0
      *
      *

    * * ``Kokkos_ARCH_KEPLER37``
      * Kepler
      * 3.7
      * K80
      * (removed in Kokkos 5.0)

    * * ``Kokkos_ARCH_KEPLER35``
      * Kepler
      * 3.5
      * K40, K20
      * (removed in Kokkos 5.0)

    * * ``Kokkos_ARCH_KEPLER32``
      * Kepler
      * 3.2
      *
      * (removed in Kokkos 5.0)

    * * ``Kokkos_ARCH_KEPLER30``
      * Kepler
      * 3.0
      * K10
      * (removed in Kokkos 5.0)


AMD GPUs
~~~~~~~~

The Kokkos naming convention is to aggregate AMD\_ and the architecture flag.

``Kokkos_ARCH_AMD_<ARCHITECTURE_FLAG>``

If the HIP backend is enabled and no AMD GPU architecture is specified,
Kokkos will attempt to autodetect the architecture flag at configuration time.

.. list-table::
    :widths: 30 15 25 30
    :header-rows: 1
    :align: left

    * - **AMD GPUs**
      - Architecture flags
      - Models
      - Notes

    * * ``Kokkos_ARCH_AMD_GFX950``
      * GFX950
      * MI355X, MI350X
      * (since Kokkos 5.1)

    * * ``Kokkos_ARCH_AMD_GFX942_APU``
      * GFX942
      * MI300A
      * (since Kokkos 4.5)

    * * ``Kokkos_ARCH_AMD_GFX942``
      * GFX942
      * MI300A, MI300X
      * (since Kokkos 4.2, since Kokkos 4.5 this should only be used for MI300X)

    * * ``Kokkos_ARCH_AMD_GFX940``
      * GFX940
      * MI300A (pre-production)
      * (since Kokkos 4.2.1)

    * * ``Kokkos_ARCH_AMD_GFX90A``
      * GFX90A
      * MI200 series
      * (since Kokkos 4.2)

    * * ``Kokkos_ARCH_AMD_GFX908``
      * GFX908
      * MI100
      * (since Kokkos 4.2)

    * * ``Kokkos_ARCH_AMD_GFX906``
      * GFX906
      * MI50, MI60
      * (since Kokkos 4.2)

    * * ``Kokkos_ARCH_AMD_GFX1201``
      * GFX1201
      * Radeon AI PRO R9700, Radeon RX 9070 XT
      * (since Kokkos 5.0)

    * * ``Kokkos_ARCH_AMD_GFX1152``
      * GFX1152
      * Radeon 860M
      * (since Kokkos 5.2)

    * * ``Kokkos_ARCH_AMD_GFX1151``
      * GFX1151
      * Strix Halo
      * (since Kokkos 5.2)

    * * ``Kokkos_ARCH_AMD_GFX1103``
      * GFX1103
      * Ryzen 8000G Phoenix series APU
      * (since Kokkos 4.5)

    * * ``Kokkos_ARCH_AMD_GFX1101``
      * GFX1101
      * Radeon RX 7800 XT, RX 7700 XT, RX 7700
      * (since Kokkos 5.2)

    * * ``Kokkos_ARCH_AMD_GFX1100``
      * GFX1100
      * Radeon RX 7900 XT
      * (since Kokkos 4.2)

    * * ``Kokkos_ARCH_AMD_GFX1030``
      * GFX1030
      * V620, W6800
      * (since Kokkos 4.2)

    * * ``Kokkos_ARCH_VEGA90A``
      * GFX90A
      * MI200 series
      * (removed in Kokkos 5.3, use ``Kokkos_ARCH_AMD_GFX90A`` instead)

    * * ``Kokkos_ARCH_VEGA908``
      * GFX908
      * MI100
      * (removed in Kokkos 5.3, use ``Kokkos_ARCH_AMD_GFX908`` instead)

    * * ``Kokkos_ARCH_VEGA906``
      * GFX906
      * MI50, MI60
      * (removed in Kokkos 5.3, use ``Kokkos_ARCH_AMD_GFX906`` instead)

    * * ``Kokkos_ARCH_VEGA900``
      * GFX900
      * MI25
      * (removed in Kokkos 4.0)

HYGON DCUs
~~~~~~~~~~

:red:`[Experimental]` Support for HYGON DCUs (Deep Computing Units) goes through the HIP backend.
The Kokkos naming convention is to aggregate HYGON\_ and the architecture flag, similarly to AMD GPUs.

``Kokkos_ARCH_HYGON_<ARCHITECTURE_FLAG>``

.. list-table::
    :widths: 30 15 25 30
    :header-rows: 1
    :align: left

    * - **HYGON DCUs**
      - Architecture flags
      - Models
      - Notes

    * * ``Kokkos_ARCH_HYGON_GFX936``
      * GFX936
      * BW1000
      * (since Kokkos 5.3)

Intel GPUs
~~~~~~~~~~

.. list-table::
    :widths: 15 25 35 25
    :header-rows: 1
    :align: left

    * - CMake option
      - Architecture
      - Models
      - Notes

    * * ``Kokkos_ARCH_INTEL_PVC``
      * Xe-HPC (Ponte Vecchio)
      * Intel Data Center GPU Max 1550
      *

    * * ``Kokkos_ARCH_INTEL_BMG``
      * Intel Arc Battlemage
      * Intel Arc Pro B70
      * (since Kokkos 5.3)

    * * ``Kokkos_ARCH_INTEL_XEHP``
      * Xe-HP
      *
      *

    * * ``Kokkos_ARCH_INTEL_DG2``
      * Intel DG2
      * Intel Flex, Intel Arc
      * (since Kokkos 4.7)

    * * ``Kokkos_ARCH_INTEL_DG1``
      * Iris Xe MAX (DG1)
      *
      *

    * * ``Kokkos_ARCH_INTEL_GEN12LP``
      * Gen12LP
      * Intel UHD Graphics 770
      *

    * * ``Kokkos_ARCH_INTEL_GEN11``
      * Gen11
      * Intel UHD Graphics
      *

    * * ``Kokkos_ARCH_INTEL_GEN9``
      * Gen9
      * Intel HD Graphics 510, Intel Iris Pro Graphics 580
      *

    * *
      *
      *
      *

    * * ``Kokkos_ARCH_INTEL_GEN``
      * Just-In-Time compilation [#arch_intel_gen]_ for Intel GPUs in particular
      *
      *

.. [#arch_intel_gen] ``Kokkos_ARCH_INTEL_GEN`` enables Just-In-Time compilation
  for Intel GPUs whereas all the other flags for Intel compilers request
  Ahead-Of-Time compilation.

  Just-In-Time (JIT) compilation means that the compiler is invoked again when
  the binaries created are actually executed and only at that point the
  architecture to compile for is determined.

  On the other hand, Ahead-Of-Time (AOT) compilation describes the standard
  model where the compiler is only invoked once to create the binary and the
  architecture to compile for is determined before the program is run.
