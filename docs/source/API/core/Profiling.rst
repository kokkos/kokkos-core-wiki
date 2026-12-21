Profiling and Tuning
====================

Kokkos exposes an instrumentation interface that lets applications annotate
their execution and lets external tools observe Kokkos runtime events. The
same subsystem also provides the callback-based tuning interface used by
autotuning tools.

.. list-table::
   :align: left
   :widths: 30 70

   * - :doc:`profiling/application_instrumentation`
     - Application-facing instrumentation APIs such as regions, sections,
       scope wrappers, events, and metadata.
   * - :doc:`profiling/loading_tools`
     - How Kokkos loads a profiling tool, which command-line arguments and
       environment variables control it, and how tool arguments are passed.
   * - :doc:`profiling/callbacks`
     - Reference for the profiling callback ABI implemented by a tool library.
   * - :doc:`profiling/tuning`
     - Reference for the tuning callback ABI and the runtime knobs that enable
       tuning of Kokkos internals.

.. toctree::
   :hidden:
   :maxdepth: 1

   ./profiling/application_instrumentation
   ./profiling/loading_tools
   ./profiling/callbacks
   ./profiling/tuning
