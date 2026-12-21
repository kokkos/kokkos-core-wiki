``TeamThreadRange``
===================

.. role::cpp(code)
    :language: cpp

Header File: ``<Kokkos_Core.hpp>``

Usage
-----

.. code-block:: cpp

    parallel_for(TeamThreadRange(team,range), [=] (int i) {...});
    parallel_for(TeamThreadRange(team,range),
        [=] (const thread_handle& th, int i) {...});
    parallel_reduce(TeamThreadRange(team,begin,end), 
        [=] (int i, double& lsum) {...},sum);
    parallel_reduce(TeamThreadRange(team,begin,end),
        [=] (const thread_handle& th, int i, double& lsum) {...},sum);
    parallel_scan(TeamThreadRange(team,begin,end),
        [=] (int i, double& lsum, bool final) {...},sum);
    parallel_scan(TeamThreadRange(team,begin,end),
        [=] (const thread_handle& th, int i, double& lsum, bool final) {...},sum);

TeamThreadRange is a `nested execution policy <./NestedPolicies.html>`_ used inside hierarchical parallelism. In contrast to global policies, the public interface for nested policies is implemented as functions, in order to enable implicit templating on the execution space type via the team handle.

Synopsis 
--------

.. code-block:: cpp
    
    template<class TeamMemberType, class iType>
    /* implementation defined */ TeamThreadRange(TeamMemberType team, iType count);
    
    template<class TeamMemberType, class iType1, class iType2>
    /* implementation defined */ TeamThreadRange(TeamMemberType team, iType1 begin, iType2 end);

Description
-----------

.. code-block:: cpp

    template<class TeamMemberType, class iType>
    /* Implementation defined */ TeamThreadRange(TeamMemberType team, iType count);

\
    Splits the index range ``0`` to ``count-1`` over the threads of the team. 

    * **Arguments**  
        - ``team``: a handle to the calling team execution context.
        - ``count``: index range length. 

    * **Returns**    
        - Implementation defined type.

    * **Requirements**   
        - ``TeamMemberType`` is a type that models `TeamHandle <./TeamHandleConcept.html>`_
        - ``std::is_integral<iType>::value`` is true.
        - Every member thread of ``team`` must call the operation in the same branch, i.e. it is not legal to have some threads call this function in one branch, and the other threads of ``team`` call it in another branch.
        - ``count >= 0`` is true;
 
.. code-block:: cpp
    
    template<class TeamMemberType, class iType1, class iType2>
    /* Implementation defined */ TeamThreadRange(TeamMemberType team, iType1 begin, iType2 end);
   
\
    Splits the index range ``begin`` to ``end-1`` over the threads of the team. 

    * **Arguments**   
        - ``team``: a handle to the calling team execution context.
        - ``begin``: index range begin. 
        - ``end``: index range end.

    * **Returns**   
        - Implementation defined type.

    * **Requirements**   
        - ``TeamMemberType`` is a type that models `TeamHandle <./TeamHandleConcept.html>`_
        - ``std::is_integral<iType1>::value`` is true.
        - ``std::is_integral<iType2>::value`` is true.
        - Every member thread of ``team`` must call the operation in the same branch, i.e. it is not legal to have some threads call this function in one branch, and the other threads of ``team`` call it in another branch.
        - ``end >= begin`` is true;

Thread handle closures
----------------------

The closure may take a `thread handle <ThreadHandleConcept.html>`_ before the index. Kokkos then passes a handle for the calling team thread. Use that handle to build a ``RangePolicy`` with `ThreadVectorRange <ThreadVectorRange.html>`_ semantics.

.. list-table::
   :widths: 28 72
   :header-rows: 1
   :align: left

   * - Pattern
     - Closure

   * - ``parallel_for``
     - ``(i)`` or ``(const thread_handle&, i)``

   * - ``parallel_reduce``
     - ``(i, value)`` or ``(const thread_handle&, i, value)``

   * - ``parallel_scan``
     - ``(i, value, final)`` or ``(const thread_handle&, i, value, final)``

Pass the index by value or by const reference. ``parallel_for(TeamThreadRange, ...)`` rejects a non-const reference index.

``parallel_scan`` with a thread handle is unavailable on the OpenACC backend, and deadlocks for the SYCL backend on NVIDIA GPUs (`#9817 <https://github.com/kokkos/kokkos/pull/9817>`_).

Examples
--------

.. code-block:: cpp

    typedef TeamPolicy<>::member_type team_handle;
    parallel_for(TeamPolicy<>(N,AUTO,4), KOKKOS_LAMBDA (const team_handle& team) {
        int n = team.league_rank();
        parallel_for(TeamThreadRange(team,M), [&] (const int& i) {
            A(n,i) = B(n) + i;
        });
        team.team_barrier();
        int team_sum;
        parallel_reduce(TeamThreadRange(team,M), [&] (const int& i, int& lsum) {
            lsum += A(n,i);
        },team_sum);
        single(PerTeam(team),[&] () {
            A_rowsum(n) += team_sum;
        });
    });
