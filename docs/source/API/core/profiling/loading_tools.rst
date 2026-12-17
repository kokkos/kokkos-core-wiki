Loading Profiling Tools
=======================

Kokkos can load a profiling tool at runtime. This lets the same application
binary be run with or without a tool, and with different tools, without
recompiling the application.

Runtime Requirements
--------------------

Runtime loading of an external tool library requires Kokkos to be built with
``Kokkos_ENABLE_LIBDL=ON``. This enables dynamic loading through the platform
dynamic linker.

Selecting a Tool
----------------

The primary mechanisms for selecting a tool library are:

- the command-line argument ``--kokkos-tools-libs=...``
- the environment variable ``KOKKOS_TOOLS_LIBS``

The value is a library name or full path to a shared library implementing the
Kokkos profiling callback interface.

.. code-block:: bash

   ./my-app --kokkos-tools-libs=/path/to/libkp_kernel_timer.so

or

.. code-block:: bash

   export KOKKOS_TOOLS_LIBS=/path/to/libkp_kernel_timer.so
   ./my-app

Kokkos also recognizes the deprecated environment variable
``KOKKOS_PROFILE_LIBRARY``. New documentation should prefer
``KOKKOS_TOOLS_LIBS``.

Tool Arguments and Help
-----------------------

Additional arguments for the loaded tool may be passed through:

- ``--kokkos-tools-args="..."``
- ``KOKKOS_TOOLS_ARGS``

Tool help may be requested with:

- ``--kokkos-tools-help``

When Kokkos passes tool arguments to the tool callback, the application name is
prepended if the arguments came from ``--kokkos-tools-args``.

Selection Mechanisms and Precedence
-----------------------------------

Tool-related settings also appear as members of
:doc:`../initialize_finalize/InitializationSettings`, which can be passed to
``Kokkos::initialize(InitializationSettings const&)``:

- ``tools_libs``
- ``tools_help``
- ``tools_args``

Applications may choose the struct interface, the command-line interface, or
environment variables. The command-line options are documented in the
Programming Guide's initialization chapter, while this page describes the
profiling-specific behavior.

When using ``Kokkos::initialize(argc, argv)``, the command-line options
override the corresponding environment variables.

When using ``Kokkos::initialize(InitializationSettings const&)``, the values in
``InitializationSettings`` override the corresponding environment variables.

Semicolon-Separated Libraries
-----------------------------

When ``KOKKOS_TOOLS_LIBS`` or ``--kokkos-tools-libs`` contains a
semicolon-separated list, only the first library is selected by Kokkos core.
To learn more about tool composition, see
`Tool Chaining <https://github.com/kokkos/kokkos-tools/wiki/Tool-Chaining>`__.

See also
--------

- :doc:`callbacks`
- :doc:`tuning`
- :doc:`../../../ProgrammingGuide/Initialization`
