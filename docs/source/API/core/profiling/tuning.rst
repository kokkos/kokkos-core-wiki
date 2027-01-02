Tuning Interface
================

Kokkos supports callback-based autotuning tools in addition to profiling tools.
This interface is enabled only when Kokkos is built with
``Kokkos_ENABLE_TUNING=ON``.

Enabling Tuning
---------------

Two pieces are required:

1. build Kokkos with ``Kokkos_ENABLE_TUNING=ON``
2. enable runtime exposure of internal Kokkos tuning opportunities with
   ``--kokkos-tune-internals`` or ``KOKKOS_TUNE_INTERNALS=1``

When tuning is enabled, Kokkos can expose tunable runtime parameters such as
execution-policy choices to the loaded tool instead of relying only on internal
heuristics.

Related runtime settings are also available through
:doc:`../initialize_finalize/InitializationSettings` as ``tune_internals``.

Callback Model
--------------

The tuning interface is part of the same C callback ABI as profiling. A tuning
tool declares variables and goals, begins a context, provides requested values,
and receives the observed goal value at the end of that context.

Tuning Data Types
-----------------

The core data types include:

- ``Kokkos_Tools_VariableInfo``
- ``Kokkos_Tools_VariableValue``
- ``Kokkos_Tools_ValueSet``
- ``Kokkos_Tools_ValueRange``
- ``Kokkos_Tools_OptimizationGoal``

These describe the type, candidate values, and optimization goal for context
variables and tunable outputs.

Tuning Callbacks
----------------

.. code-block:: cpp

   extern "C" void kokkosp_declare_input_type(
       const char* name, const size_t id, Kokkos_Tools_VariableInfo* info);

   extern "C" void kokkosp_declare_output_type(
       const char* name, const size_t id, Kokkos_Tools_VariableInfo* info);

   extern "C" void kokkosp_declare_optimization_goal(
       const size_t context, const Kokkos_Tools_OptimizationGoal goal);

   extern "C" void kokkosp_begin_context(const size_t context);

   extern "C" void kokkosp_request_values(
       const size_t context,
       const size_t num_inputs, const Kokkos_Tools_VariableValue* inputs,
       const size_t num_outputs, Kokkos_Tools_VariableValue* outputs);

   extern "C" void kokkosp_end_context(
       const size_t context, Kokkos_Tools_VariableValue goal_value);

In practice:

- ``kokkosp_declare_input_type`` describes context variables seen by the tool
- ``kokkosp_declare_output_type`` describes tunable outputs the tool may choose
- ``kokkosp_declare_optimization_goal`` states whether a metric should be
  minimized or maximized
- ``kokkosp_begin_context`` starts a tuning episode
- ``kokkosp_request_values`` asks the tool to choose candidate values
- ``kokkosp_end_context`` reports the resulting objective value

Scope
-----

This page documents the callback ABI exposed by Kokkos core. Tool-specific
tuning policies, search algorithms, and output formats belong in the
documentation of the individual tuning tool.

See also
--------

- :doc:`callbacks`
- :doc:`loading_tools`
- :doc:`../../../get-started/configuration-guide`
