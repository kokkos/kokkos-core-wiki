``ThreadHandleConcept``
=======================

.. role:: cpp(code)
    :language: cpp

Header File: ``<Kokkos_Core.hpp>``

ThreadHandleConcept defines the concept for ``member_type::thread_handle`` of ``TeamPolicy``.
The actual type is defined through the policies, but meets the following API.
Note that the specific classes are only part of the public API as provided by ``TeamPolicy`` and only their parts as defined by the ``ThreadHandleConcept``.
The actual name of the class, as well as potential template parameters, existing
constructors, member functions going beyond the concept, etc., are NOT part of the public Kokkos API
and are thus subject to change.

The concept is ``Kokkos::Experimental::ThreadHandle``.
A type models it when it aliases itself as ``thread_handle``.

Construct a thread handle from the team member that is executing the kernel, or receive it as the first argument of a `TeamThreadRange <TeamThreadRange.html>`_ closure.
The handle refers to that team member and is valid only while the team member remains in scope.
Passing it to `RangePolicy <RangePolicy.html>`_ selects vector-lane parallelism (`ThreadVectorRange <ThreadVectorRange.html>`_ semantics) inside a kernel launched with `TeamPolicy <TeamPolicy.html>`_.
``parallel_for``, ``parallel_reduce``, and ``parallel_scan`` accept that policy.
Invoke it from a single team thread.
Nesting another vector-level loop inside it is not permitted.

``parallel_scan`` with a thread handle is unavailable on the OpenACC backend, and deadlocks for the SYCL backend on NVIDIA GPUs (`#9817 <https://github.com/kokkos/kokkos/pull/9817>`_).


Description
-----------

.. cpp:class:: ThreadHandleConcept


   .. rubric:: Public nested aliases

   .. cpp:type:: member_type

      The team-member type this handle was built from. It models `TeamHandleConcept <TeamHandleConcept.html>`_.

   .. cpp:type:: execution_space

      ``member_type::execution_space``.

   .. cpp:type:: thread_handle

      Alias of the handle type itself.

   .. rubric:: Constructors

   .. cpp:function:: KOKKOS_INLINE_FUNCTION constexpr ThreadHandleConcept(TeamMemberType const& team)

      Bind the handle to ``team``.

   .. rubric:: Team-member access

   .. cpp:member:: TeamMemberType const& team_member

      The team member this handle refers to.

   .. cpp:function:: KOKKOS_INLINE_FUNCTION int team_rank() const

      Returns: ``team_member.team_rank()``.

   .. cpp:function:: KOKKOS_INLINE_FUNCTION int team_size() const

      Returns: ``team_member.team_size()``.

Examples
--------

.. code-block:: cpp

    using team_policy_t   = Kokkos::TeamPolicy<>;
    using team_member_t   = team_policy_t::member_type;
    using thread_handle_t = team_member_t::thread_handle;

    Kokkos::parallel_for(team_policy_t(N, Kokkos::AUTO()),
        KOKKOS_LAMBDA(const team_member_t& team) {
          // Construct from the team member.
          thread_handle_t th(team);

          // Or receive the handle for the calling team thread.
          Kokkos::parallel_for(Kokkos::TeamThreadRange(team, M),
              [&](const thread_handle_t& handle, int i) {
                Kokkos::parallel_for(Kokkos::RangePolicy(handle, 0, K),
                    [=](int j) { /* vector lanes of this team thread */ });
              });
        });
