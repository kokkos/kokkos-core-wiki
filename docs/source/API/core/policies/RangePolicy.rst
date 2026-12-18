``RangePolicy``
===============

.. role::cpp(code)
    :language: cpp

Header File: ``<Kokkos_Core.hpp>``

Usage
-----

.. code-block:: cpp

    Kokkos::RangePolicy<...>(begin, end)
    Kokkos::RangePolicy<...>(begin, end, chunk_size)
    Kokkos::RangePolicy<...>(exec, begin, end)
    Kokkos::RangePolicy<...>(exec, begin, end, chunk_size)

    // CTAD Constructors (since 4.3)
    Kokkos::RangePolicy(begin, end)
    Kokkos::RangePolicy(begin, end, chunk_size)
    Kokkos::RangePolicy(exec, begin, end)
    Kokkos::RangePolicy(exec, begin, end, chunk_size)

    // Team member: TeamVectorRange semantics (inside a TeamPolicy kernel)
    Kokkos::RangePolicy(team, begin, end)
    Kokkos::RangePolicy(team, count)

    // Thread handle: ThreadVectorRange semantics (inside a TeamPolicy kernel)
    Kokkos::RangePolicy(thread_handle, begin, end)
    Kokkos::RangePolicy(thread_handle, count)

RangePolicy defines an execution policy for a 1D iteration space starting at ``begin`` and going to ``end`` with an open interval.
Constructed from an execution space, it is a flat range. Constructed from a team member or from a `thread handle <ThreadHandleConcept.html>`_, it is a nested range inside a `TeamPolicy <TeamPolicy.html>`_ kernel.

Synopsis
--------

.. code-block:: cpp

    struct Kokkos::ChunkSize {
        explicit ChunkSize(int value_);
    };

    template<class ... Args>
    struct Kokkos::RangePolicy {
        using execution_policy = RangePolicy;
        using member_type = PolicyTraits<Args...>::index_type;

        // Inherited from PolicyTraits<Args...>
        using execution_space   = PolicyTraits<Args...>::execution_space;
        using schedule_type     = PolicyTraits<Args...>::schedule_type;
        using work_tag          = PolicyTraits<Args...>::work_tag;
        using index_type        = PolicyTraits<Args...>::index_type;
        using iteration_pattern = PolicyTraits<Args...>::iteration_pattern;
        using launch_bounds     = PolicyTraits<Args...>::launch_bounds;

        // Constructors
        RangePolicy(const RangePolicy&) = default;
        RangePolicy(RangePolicy&&) = default;

        RangePolicy();

        RangePolicy( index_type work_begin
                   , index_type work_end );

        RangePolicy( index_type work_begin
                   , index_type work_end
                   , ChunkSize chunk_size );

        RangePolicy( const execution_space & work_space
                   , index_type work_begin
                   , index_type work_end );

        RangePolicy( const execution_space & work_space
                   , index_type work_begin
                   , index_type work_end
                   , ChunkSize chunk_size );

        // retrieve chunk_size
        index_type chunk_size() const;
        // set chunk_size to a discrete value
        RangePolicy& set_chunk_size(int chunk_size_);

        // return ExecSpace instance provided to the constructor
        const execution_space & space() const;
        // return Range begin
        KOKKOS_FUNCTION member_type begin() const;
        // return Range end
        KOKKOS_FUNCTION member_type end()   const;
    };

Parameters
----------

General Template Arguments
~~~~~~~~~~~~~~~~~~~~~~~~~~

Valid template arguments for ``RangePolicy`` are described `here <../Execution-Policies.html#common-arguments-for-all-execution-policies>`_

Public Class Members
--------------------

Constructors
~~~~~~~~~~~~

.. cpp:function:: explicit ChunkSize(int value_)

   Provide a hint for optimal chunk-size to be used during scheduling.
   For the SYCL backend, the workgroup size used in a ``parallel_for`` kernel can be set via this passed to ``RangePolicy``.

   .. note:: ``ChunkSize`` constructor ``explicit`` since Kokkos 4.4

.. cpp:function:: RangePolicy()

   Default Constructor uninitialized policy.

.. cpp:function:: RangePolicy(int64_t begin, int64_t end)

   Provide a start and end index.

.. cpp:function:: RangePolicy(int64_t begin, int64_t end, ChunkSize chunk_size)

   Provide a start and end index as well as a ``ChunkSize``.

.. cpp:function:: RangePolicy(const ExecutionSpace& space, int64_t begin, int64_t end)

   Provide a start and end index and an ``ExecutionSpace`` instance to use as the execution resource.

.. cpp:function:: RangePolicy(const ExecutionSpace& space, int64_t begin, int64_t end, ChunkSize chunk_size)

   Provide a start and end index and an ``ExecutionSpace`` instance to use as the execution resource, as well as a ``ChunkSize``.

Preconditions:
^^^^^^^^^^^^^^

* The start index must not be greater than the end index.
* The actual constructors are templated so we can check that they are converted to ``index_type`` safely (see `#6754 <https://github.com/kokkos/kokkos/pull/6754>`_).

CTAD Constructors (since 4.3):
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: cpp

   int64_t work_begin = /* ... */; // conversions as well
   int64_t work_end   = /* ... */; // conversions as well
   ChunkSize cs       = /* ... */; // conversions as well
   DefaultExecutionSpace des;      // conversions as well
   SomeExecutionSpace ses;         // different from DefaultExecutionSpace

   // Deduces to RangePolicy<>
   RangePolicy rp0;
   RangePolicy rp1(work_begin, work_end);
   RangePolicy rp2(work_begin, work_end, cs);
   RangePolicy rp3(des, work_begin, work_end);
   RangePolicy rp4(des, work_begin, work_end, cs);

   // Deduces to RangePolicy<SomeExecutionSpace>
   RangePolicy rp5(ses, work_begin, work_end);
   RangePolicy rp6(ses, work_begin, work_end, cs);

Constructors from a team member or thread handle
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Inside a kernel launched with `TeamPolicy <TeamPolicy.html>`_, ``RangePolicy`` can be built from the team member or from a `thread handle <ThreadHandleConcept.html>`_. Class template argument deduction yields ``RangePolicy<Handle>``. A team-member policy is valid for ``parallel_for`` and ``parallel_reduce``. A thread-handle policy is valid for ``parallel_for``, ``parallel_reduce``, and ``parallel_scan``.

.. code-block:: cpp

   using team_member_t   = TeamPolicy<>::member_type;
   using thread_handle_t = team_member_t::thread_handle;

   // TeamVectorRange over [begin, end). Closure takes the index.
   RangePolicy(team, begin, end);
   RangePolicy(team, count);  // [0, count)

   // ThreadVectorRange over the calling team thread's vector lanes.
   RangePolicy(thread_handle_t(team), begin, end);
   RangePolicy(th, count);  // [0, count)

``chunk_size()`` returns ``1`` for these specializations, and ``set_chunk_size`` has no effect.

``RangePolicy(team, ...)`` runs on the threads of the team and their vector lanes. Its closure takes only the index. To split work across team threads and then use vector lanes inside one thread, use `TeamThreadRange <TeamThreadRange.html>`_ and take a `thread handle <ThreadHandleConcept.html>`_ as the first closure argument. ``RangePolicy(thread_handle, ...)`` is a vector-level loop: invoke it from a single team thread, and do not nest another vector-level loop inside it.

Examples
--------

.. code-block:: cpp

    RangePolicy<> policy_1(0, N);
    RangePolicy<Cuda> policy_2(5,N-5);
    RangePolicy<Schedule<Dynamic>, OpenMP> policy_3(n,m);
    RangePolicy<IndexType<int>, Schedule<Dynamic>> policy_4(0, K);
    RangePolicy<> policy_6(-3,N+3, ChunkSize(8));
    RangePolicy<OpenMP> policy_7(OpenMP(), 0, N, ChunkSize(4));

Note: providing a single integer as a policy to a parallel pattern, implies a defaulted ``RangePolicy``

.. code-block:: cpp

    // These two calls are identical
    parallel_for("Loop", N, functor);
    parallel_for("Loop", RangePolicy<>(0, N), functor);
