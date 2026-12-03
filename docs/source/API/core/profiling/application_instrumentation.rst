Application Instrumentation
===========================

Kokkos applications can emit profiling information directly to annotate
application execution for profiling tools. These calls are no-ops unless a
profiling tool is loaded, so they can be left in production code.

Regions
-------

Regions represent strictly nested scopes.

.. code-block:: cpp

   #include <Kokkos_Core.hpp>

   void solve() {
     Kokkos::Profiling::pushRegion("solve");
     // work
     Kokkos::Profiling::popRegion();
   }

Every ``pushRegion`` must be matched by a later ``popRegion``.

``Kokkos::Profiling::ScopedRegion``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ScopedRegion`` is a convenience wrapper for the common case where a region
should start on entry to a scope and end automatically on exit.

.. code-block:: cpp

   #include <Kokkos_Profiling_ScopedRegion.hpp>

   void do_work() {
     Kokkos::Profiling::ScopedRegion region("do_work");
     // work
   }

This is useful when the code has multiple exits or non-trivial control flow.

Sections
--------

Sections represent named intervals identified by a section ID. Unlike regions,
sections do not need to follow strict stack nesting and may overlap.

.. code-block:: cpp

   #include <Kokkos_Core.hpp>

   void step() {
     uint32_t section_id = 0;
     Kokkos::Profiling::createProfileSection("step", &section_id);
     Kokkos::Profiling::startSection(section_id);
     // work
     Kokkos::Profiling::stopSection(section_id);
     Kokkos::Profiling::destroyProfileSection(section_id);
   }

``Kokkos::Profiling::ProfilingSection``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ProfilingSection`` is a small wrapper that owns a section ID and destroys the
section automatically when the object leaves scope.

.. code-block:: cpp

   #include <Kokkos_Profiling_ProfileSection.hpp>

   void step() {
     Kokkos::Profiling::ProfilingSection section("step");
     section.start();
     // work
     section.stop();
   }

Events
------

``Kokkos::Profiling::markEvent(name)`` records an instantaneous named event.
Use it for markers that do not naturally have duration.

.. code-block:: cpp

   Kokkos::Profiling::markEvent("assembled preconditioner");

Metadata
--------

``Kokkos::Tools::declareMetadata(key, value)`` attaches string key-value
metadata to the loaded tool.

.. code-block:: cpp

   Kokkos::Tools::declareMetadata("solver", "cg");
   Kokkos::Tools::declareMetadata("problem_size", "1000000");

This is useful for run configuration, algorithm choice, machine metadata, or
other context that helps interpret profiling output.

What Tools Observe
------------------

Tools may observe application annotations together with Kokkos runtime events
via the corresponding tool callback ABI documented in :doc:`callbacks`.

See also
--------

- :doc:`loading_tools`
