NextSilicon Backend Notes
#########################

.. warning::
   The NextSilicon backend does not support ``long double`` in device code.
   ``long double`` remains supported in host code, but applications that
   use it in code compiled for offload may fail to compile or run correctly.

To get started with the NextSilicon backend, configure Kokkos with the
NextSilicon backend enabled and use the NextSilicon CMake toolchain file:

.. code-block:: sh

    cmake -S ... -B ... \
      -DKokkos_ENABLE_NEXTSILICON=ON \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_TOOLCHAIN_FILE=$NEXT_HOME/share/cmake/Modules/next-toolchain.cmake

The NextSilicon installation usually sets ``NEXT_HOME`` to the root of your
NextSilicon installation. If not, set it, or provide the path directly above.

The NextSilicon backend requires the following configuration options:

* ``-DCMAKE_BUILD_TYPE=RelWithDebInfo``: Kokkos and all translation units that
  contain code to be offloaded to the accelerator should be compiled with this
  option. Usually, this includes your Kokkos install and all of your application
  objects.

* ``-DCMAKE_TOOLCHAIN_FILE=$NEXT_HOME/share/cmake/Modules/next-toolchain.cmake``:
  This toolchain file is provided as part of the NextSilicon installation.
  Configures CMake to use the NextSilicon toolchain correctly.

If you see warnings related to ``long double`` and you are not actually using
``long double`` during execution, you can additionally supply:

* ``-DCMAKE_CXX_FLAGS="-Wno-ns-unsupported-type"``

This option suppresses those warnings, but if your application uses
``long double`` in device code, you may still run into errors.
