Profiling Callback ABI
======================

This page documents the C callback interface implemented by a profiling tool
library.

A tool may define any subset of the recognized symbols. If a callback is not
present, Kokkos simply does not invoke it.

Interface Version
-----------------

The interface version passed to a tool is encoded as a revision date:

.. code-block:: cpp

   #define KOKKOSP_INTERFACE_VERSION 20261022

Kokkos passes this value to ``kokkosp_init_library`` so that the tool can
reason about the interface it is being asked to implement.

Core Data Structures
--------------------

``Kokkos_Profiling_KokkosPDeviceInfo``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: cpp

   struct Kokkos_Profiling_KokkosPDeviceInfo {
     size_t deviceID;
   };

This struct is part of the initialization callback signature.

``Kokkos_Profiling_SpaceHandle``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: cpp

   struct Kokkos_Profiling_SpaceHandle {
     char name[64];
   };

This identifies a Kokkos memory space for allocation, deallocation, and deep
copy callbacks.

``Kokkos_Tools_ToolSettings``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: cpp

   struct Kokkos_Tools_ToolSettings {
     bool requires_global_fencing;
     bool padding[255];
   };

If the tool sets ``requires_global_fencing = false`` in
``kokkosp_request_tool_settings``, Kokkos will not automatically perform global
fences around kernel and region callbacks.

``Kokkos_Tools_ToolProgrammingInterface``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: cpp

   typedef void (*Kokkos_Tools_toolInvokedFenceFunction)(const uint32_t);

   struct Kokkos_Tools_ToolProgrammingInterface {
     Kokkos_Tools_toolInvokedFenceFunction fence;
     Kokkos_Tools_functionPointer padding[31];
   };

This struct provides tool-callable actions back into Kokkos.

Initialization and Argument Callbacks
-------------------------------------

.. code-block:: cpp

   extern "C" void kokkosp_init_library(
       const int loadSeq,
       const uint64_t interfaceVer,
       const uint32_t devInfoCount,
       Kokkos_Profiling_KokkosPDeviceInfo* deviceInfo);

   extern "C" void kokkosp_request_tool_settings(
       const uint32_t num_settings,
       Kokkos_Tools_ToolSettings* settings);

   extern "C" void kokkosp_provide_tool_programming_interface(
       const uint32_t num_actions,
       Kokkos_Tools_ToolProgrammingInterface ptpi);

   extern "C" void kokkosp_print_help(char* progName);

   extern "C" void kokkosp_parse_args(int argc, char** argv);

   extern "C" void kokkosp_finalize_library();

These callbacks are associated with tool initialization, argument handling, and
finalization.

Parallel Execution Callbacks
----------------------------

.. code-block:: cpp

   extern "C" void kokkosp_begin_parallel_for(const char* name, const uint32_t devID, uint64_t* kID);
   extern "C" void kokkosp_begin_parallel_reduce(const char* name, const uint32_t devID, uint64_t* kID);
   extern "C" void kokkosp_begin_parallel_scan(const char* name, const uint32_t devID, uint64_t* kID);
   extern "C" void kokkosp_begin_single(const char* name, const uint32_t devID, uint64_t* kID);
   extern "C" void kokkosp_begin_fence(const char* name, const uint32_t devID, uint64_t* kID);

   extern "C" void kokkosp_end_parallel_for(const uint64_t kID);
   extern "C" void kokkosp_end_parallel_reduce(const uint64_t kID);
   extern "C" void kokkosp_end_parallel_scan(const uint64_t kID);
   extern "C" void kokkosp_end_single(const uint64_t kID);
   extern "C" void kokkosp_end_fence(const uint64_t kID);

For begin callbacks:

- ``name`` is the user label when available
- ``devID`` identifies the execution space instance or device
- ``kID`` is written by the tool and handed back to the matching end callback

Application Annotation Callbacks
--------------------------------

.. code-block:: cpp

   extern "C" void kokkosp_push_profile_region(const char* name);
   extern "C" void kokkosp_pop_profile_region();

   extern "C" void kokkosp_create_profile_section(const char* name, uint32_t* sec_id);
   extern "C" void kokkosp_start_profile_section(const uint32_t sec_id);
   extern "C" void kokkosp_stop_profile_section(const uint32_t sec_id);
   extern "C" void kokkosp_destroy_profile_section(const uint32_t sec_id);

   extern "C" void kokkosp_profile_event(const char* name);

These callbacks correspond to the application-facing instrumentation APIs
documented in :doc:`application_instrumentation`.

Memory and Data Motion Callbacks
--------------------------------

.. code-block:: cpp

   extern "C" void kokkosp_allocate_data(
       const Kokkos_Profiling_SpaceHandle space,
       const char* label,
       const void* const ptr,
       const uint64_t size);

   extern "C" void kokkosp_deallocate_data(
       const Kokkos_Profiling_SpaceHandle space,
       const char* label,
       const void* const ptr,
       const uint64_t size);

   extern "C" void kokkosp_begin_deep_copy(
       Kokkos_Profiling_SpaceHandle dst_handle, const char* dst_name, const void* dst_ptr,
       Kokkos_Profiling_SpaceHandle src_handle, const char* src_name, const void* src_ptr,
       uint64_t size);

   extern "C" void kokkosp_end_deep_copy();

   extern "C" void kokkosp_dual_view_sync(const char* label, const void* const ptr, bool is_device);
   extern "C" void kokkosp_dual_view_modify(const char* label, const void* const ptr, bool is_device);

These callbacks let a tool observe Kokkos memory behavior in addition to kernel
execution.

Metadata Callback
-----------------

.. code-block:: cpp

   extern "C" void kokkosp_declare_metadata(const char* key, const char* value);

This callback is driven by ``Kokkos::Tools::declareMetadata(key, value)``.

Notes
-----

- A tool does not need to implement every callback.
- The ABI is C-based even when the tool implementation is written in C++.

See also
--------

- :doc:`application_instrumentation`
- :doc:`loading_tools`
- :doc:`tuning`
