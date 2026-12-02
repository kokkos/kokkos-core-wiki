NextSilicon Backend Notes
#########################

To get started with the NextSilicon backend, configure Kokkos with the
NextSilicon backend enabled and use the NextSilicon CMake toolchain file:

.. code-block:: sh

    cmake -S ... -B ... \
      -DKokkos_ENABLE_NEXTSILICON=ON \
      -DCMAKE_TOOLCHAIN_FILE=$NEXT_HOME/share/cmake/Modules/next-toolchain.cmake

The NextSilicon installation usually sets ``NEXT_HOME`` to the root of your
NextSilicon installation. If not, set it, or provide the path directly above.

See :doc:`Known issues <../known-issues>` for current NextSilicon backend
limitations.

The NextSilicon backend requires the following configuration option:

* ``-DCMAKE_TOOLCHAIN_FILE=$NEXT_HOME/share/cmake/Modules/next-toolchain.cmake``:
  This toolchain file is provided as part of the NextSilicon installation.
  Configures CMake to use the NextSilicon toolchain correctly.
