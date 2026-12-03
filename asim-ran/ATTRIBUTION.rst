Acknowledgements
================

asim-ran is licensed under the Apache License 2.0 (see ``LICENSE``).

This software builds on the following NVIDIA base container image:

- ``nvcr.io/nvidia/cuda:12.9.1-devel-ubuntu24.04`` (``container/Dockerfile``)

By pulling and using the container, you accept the terms and conditions
of this license: `NVIDIA Deep Learning Container License <https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license>`_

The base image includes components under open-source licenses such as the
GPL; NVIDIA archives their sources at
https://developer.download.nvidia.com/compute/cuda/opensource/image.

The image and its bundled software are governed by licenses and terms as
described below:

- **NVIDIA content**: The `NVIDIA Software License Agreement <https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/>`_
  and the `Product-Specific Terms for NVIDIA AI Products <https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-nvidia-ai-products/>`_.
- **3rd party content**: Components and licenses as listed below.

NVIDIA Aerial™ repositories included as git submodules
======================================================

These sibling Aerial repositories carry their own ``LICENSE`` and, where
applicable, their own ``ATTRIBUTION.rst`` covering the third-party software
they bundle. They are not reproduced here. Other NVIDIA open-source libraries
that are compiled into asim-ran (for example MatX) are listed with their full
license text in the sections below.

- ``external/aerial-cuda-accelerated-ran`` — `NVIDIA Aerial™ CUDA-Accelerated RAN <https://github.com/NVIDIA/aerial-cuda-accelerated-ran>`_
  (Apache-2.0). Third-party notices: ``external/aerial-cuda-accelerated-ran/ATTRIBUTION.rst``.
- ``external/aerial-omniverse-digital-twin`` — `NVIDIA Aerial™ Omniverse Digital Twin <https://github.com/NVIDIA/aerial-omniverse-digital-twin>`_
  (Apache-2.0). Third-party notices: ``external/aerial-omniverse-digital-twin/ATTRIBUTION.rst``.

Third-party software included as git submodules
===============================================

MatX
----

Upstream: https://github.com/NVIDIA/MatX

Path: ``external/MatX``. Version ``v0.9.2-19-g1df71375``. License: BSD 3-Clause.

::

   BSD 3-Clause License

   Copyright (c) 2021, NVIDIA Corporation
   All rights reserved.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are met:

   1. Redistributions of source code must retain the above copyright notice, this
      list of conditions and the following disclaimer.

   2. Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.

   3. Neither the name of the copyright holder nor the names of its
      contributors may be used to endorse or promote products derived from
      this software without specific prior written permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
   AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
   IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
   DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
   FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
   DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
   SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
   CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
   OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

CUDA Core Compute Libraries (CCCL)
----------------------------------

Upstream: https://github.com/NVIDIA/cccl

Version 3.0.0 (commit ``e944297``), fetched by MatX at CMake configure time and
linked through the ``CCCL::CCCL`` interface target. CCCL supplies CUDA C++
standard-library, Thrust, and CUB functionality compiled into MatX users.

CCCL contains components under the BSD 3-Clause License and the Apache License
2.0 with LLVM Exceptions. The project license and component notices are at
https://github.com/NVIDIA/cccl/blob/v3.0.0/LICENSE.

rapids-cmake
------------

Upstream: https://github.com/rapidsai/rapids-cmake

Vendored under ``external/MatX/cmake/rapids-cmake`` and used only as CMake
dependency-management tooling for MatX. License: Apache License 2.0. The
vendored license text is at ``external/MatX/cmake/rapids-cmake/LICENSE``.

CPM.cmake
---------

Upstream: https://github.com/cpm-cmake/CPM.cmake

Version 0.40.0, downloaded by rapids-cmake at CMake configure time and used
only as dependency-management tooling. License: MIT.

::

   MIT License

   Copyright (c) 2019 Lars Melchior

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.

HDF5
----

Upstream: https://github.com/HDFGroup/hdf5

Path: ``external/hdf5`` (hdf5-2.2.0, built statically). License: BSD-3-Clause (HDF Group).
Text below is ``external/hdf5/LICENSE`` from the pinned tag.

::

   Copyright Notice and License Terms for
   HDF5 (Hierarchical Data Format 5) Software Library and Utilities
   -----------------------------------------------------------------------------

   HDF5 (Hierarchical Data Format 5) Software Library and Utilities
   Copyright 2006 by The HDF Group.

   NCSA HDF5 (Hierarchical Data Format 5) Software Library and Utilities
   Copyright 1998-2006 by The Board of Trustees of the University of Illinois.

   All rights reserved.

   This software library and utilities is covered by the 3-clause BSD License.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted for any purpose (including commercial purposes)
   provided that the following conditions are met:

   1. Redistributions of source code must retain the above copyright notice,
      this list of conditions, and the following disclaimer.

   2. Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions, and the following disclaimer in the documentation
      and/or materials provided with the distribution.

   3. Neither the name of The HDF Group, the name of the University, nor the
      name of any Contributor may be used to endorse or promote products derived
      from this software without specific prior written permission from
      The HDF Group, the University, or the Contributor, respectively.

   DISCLAIMER:
   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   “AS IS” AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
   THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
   ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
   FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
   DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
   OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
   CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
   TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

   For further details, please refer to the full license text available
   at https://opensource.org/licenses/bsd-3-clause

   You are under no obligation whatsoever to provide any bug fixes, patches, or
   upgrades to the features, functionality or performance of the source code
   ("Enhancements") to anyone; however, if you choose to make your Enhancements
   available either publicly, or directly to The HDF Group, without imposing a
   separate written license agreement for such Enhancements, then you hereby
   grant the following license: a non-exclusive, royalty-free perpetual license
   to install, use, modify, prepare derivative works, incorporate into other
   computer software, distribute, and sublicense such enhancements or derivative
   works thereof, in binary and source code form.

   -----------------------------------------------------------------------------
   -----------------------------------------------------------------------------

   Contributors:   National Center for Supercomputing Applications (NCSA) at
   the University of Illinois, Fortner Software, Unidata Program Center
   (netCDF), The Independent JPEG Group (JPEG), Jean-loup Gailly and Mark Adler
   (gzip), and Digital Equipment Corporation (DEC).

   -----------------------------------------------------------------------------

   Portions of HDF5 were developed with support from the Lawrence Berkeley
   National Laboratory (LBNL) and the United States Department of Energy
   under Prime Contract No. DE-AC02-05CH11231.

   -----------------------------------------------------------------------------

   Portions of HDF5 were developed with support from Lawrence Livermore
   National Laboratory and the United States Department of Energy under
   Prime Contract No. DE-AC52-07NA27344.

   -----------------------------------------------------------------------------

   Portions of HDF5 were developed with support from the University of
   California, Lawrence Livermore National Laboratory (UC LLNL).
   The following statement applies to those portions of the product and must
   be retained in any redistribution of source code, binaries, documentation,
   and/or accompanying materials:

      This work was partially produced at the University of California,
      Lawrence Livermore National Laboratory (UC LLNL) under contract
      no. W-7405-ENG-48 (Contract 48) between the U.S. Department of Energy
      (DOE) and The Regents of the University of California (University)
      for the operation of UC LLNL.

      DISCLAIMER:
      THIS WORK WAS PREPARED AS AN ACCOUNT OF WORK SPONSORED BY AN AGENCY OF
      THE UNITED STATES GOVERNMENT. NEITHER THE UNITED STATES GOVERNMENT NOR
      THE UNIVERSITY OF CALIFORNIA NOR ANY OF THEIR EMPLOYEES, MAKES ANY
      WARRANTY, EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY OR RESPONSIBILITY
      FOR THE ACCURACY, COMPLETENESS, OR USEFULNESS OF ANY INFORMATION,
      APPARATUS, PRODUCT, OR PROCESS DISCLOSED, OR REPRESENTS THAT ITS USE
      WOULD NOT INFRINGE PRIVATELY- OWNED RIGHTS. REFERENCE HEREIN TO ANY
      SPECIFIC COMMERCIAL PRODUCTS, PROCESS, OR SERVICE BY TRADE NAME,
      TRADEMARK, MANUFACTURER, OR OTHERWISE, DOES NOT NECESSARILY CONSTITUTE
      OR IMPLY ITS ENDORSEMENT, RECOMMENDATION, OR FAVORING BY THE UNITED
      STATES GOVERNMENT OR THE UNIVERSITY OF CALIFORNIA. THE VIEWS AND
      OPINIONS OF AUTHORS EXPRESSED HEREIN DO NOT NECESSARILY STATE OR REFLECT
      THOSE OF THE UNITED STATES GOVERNMENT OR THE UNIVERSITY OF CALIFORNIA,
      AND SHALL NOT BE USED FOR ADVERTISING OR PRODUCT ENDORSEMENT PURPOSES.

   -----------------------------------------------------------------------------

   Portions of HDF5 were developed with support from the National Science
   Foundation under Federal Award No. 2534078.

   -----------------------------------------------------------------------------

Third-party software built into the container image
===================================================

The following libraries are fetched and built from source by ``CMakeLists.txt``
or ``container/Dockerfile`` at the versions noted.

NVIDIA MathDx (cuFFTDx)
-----------------------

Upstream: https://developer.nvidia.com/mathdx

Version 25.06.1 (CUDA 12 variant), downloaded by ``container/Dockerfile``.
cuPHY uses the cuFFTDx header library for GPU FFT operations and links the
``mathdx::cufftdx`` CMake target.

License: NVIDIA proprietary software license. See
https://docs.nvidia.com/cuda/cufftdx/license.html.

nlohmann/json
-------------

Upstream: https://github.com/nlohmann/json

Version 3.7.3, fetched by CMake ``FetchContent``. License: MIT.

::

   MIT License

   Copyright (c) 2013-2019 Niels Lohmann

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.

fmtlib
------

Upstream: https://github.com/fmtlib/fmt

Version 10.2.1. License: MIT (with the binary-embedding exception below).

::

   Copyright (c) 2012 - present, Victor Zverovich and {fmt} contributors

   Permission is hereby granted, free of charge, to any person obtaining
   a copy of this software and associated documentation files (the
   "Software"), to deal in the Software without restriction, including
   without limitation the rights to use, copy, modify, merge, publish,
   distribute, sublicense, and/or sell copies of the Software, and to
   permit persons to whom the Software is furnished to do so, subject to
   the following conditions:

   The above copyright notice and this permission notice shall be
   included in all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
   EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
   NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
   LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
   OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
   WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

   --- Optional exception to the license ---

   As an exception, if, as a result of your compiling your source code, portions
   of this Software are embedded into a machine-executable object form of such
   source code, you may redistribute such embedded portions in such object form
   without including the above copyright and permission notices.

Fmtlog
------

Upstream: https://github.com/MengRao/fmtlog

Built with a local patch (``container/fmtlog.patch``) that drops the bundled ``fmt`` submodule in favour of the system install. License: MIT.

::

   MIT License

   Copyright (c) 2021 Meng Rao <raomeng1@gmail.com>

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.

libyaml
-------

Upstream: https://github.com/yaml/libyaml

Version 0.2.5. License: MIT.

::

   Copyright (c) 2017-2020 Ingy döt Net
   Copyright (c) 2006-2016 Kirill Simonov

   Permission is hereby granted, free of charge, to any person obtaining a copy of
   this software and associated documentation files (the "Software"), to deal in
   the Software without restriction, including without limitation the rights to
   use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
   of the Software, and to permit persons to whom the Software is furnished to do
   so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.

yaml-cpp
--------

Upstream: https://github.com/jbeder/yaml-cpp

Versions 0.8.0 and 0.9.0. Version 0.8.0 is built by ``container/Dockerfile``
for the cuBB dependency stack. Version 0.9.0 is fetched by the AODT client
build and statically linked into the ``aodt_client.config._config`` Python
extension. Both versions are licensed under MIT.

::

   Copyright (c) 2008-2015 Jesse Beder.

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.

CLI11
-----

Upstream: https://github.com/CLIUtils/CLI11

Version 2.5.0. License: BSD 3-Clause.

::

   CLI11 2.2 Copyright (c) 2017-2025 University of Cincinnati, developed by Henry
   Schreiner under NSF AWARD 1414736. All rights reserved.

   Redistribution and use in source and binary forms of CLI11, with or without
   modification, are permitted provided that the following conditions are met:

   1. Redistributions of source code must retain the above copyright notice, this
      list of conditions and the following disclaimer.
   2. Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.
   3. Neither the name of the copyright holder nor the names of its contributors
      may be used to endorse or promote products derived from this software without
      specific prior written permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
   ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
   WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
   DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
   ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
   (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
   LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
   ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
   (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

gsl-lite
--------

Upstream: https://github.com/gsl-lite/gsl-lite

Version 1.0.1. License: MIT.

::

   The MIT License (MIT)

   Copyright (c) 2015-2019 Martin Moene
   Copyright (c) 2019-2025 Moritz Beutel
   Copyright (c) 2015-2018, 2025 Microsoft Corporation. All rights reserved.

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.

Eigen
-----

Upstream: https://gitlab.com/libeigen/eigen

Version 3.4.1. License: Mozilla Public License 2.0 (header-only; used unmodified).

::

   Eigen is primarily MPL2 licensed. See COPYING.MPL2 and these links:
     http://www.mozilla.org/MPL/2.0/
     http://www.mozilla.org/MPL/2.0/FAQ.html

   Some files contain third-party code under BSD or LGPL licenses, whence the other
   COPYING.* files here.

   All the LGPL code is either LGPL 2.1-only, or LGPL 2.1-or-later.
   For this reason, the COPYING.LGPL file contains the LGPL 2.1 text.

   If you want to guarantee that the Eigen code that you are #including is licensed
   under the MPL2 and possibly more permissive licenses (like BSD), #define this
   preprocessor symbol:
     EIGEN_MPL2_ONLY
   For example, with most compilers, you could add this to your project CXXFLAGS:
     -DEIGEN_MPL2_ONLY
   This will cause a compilation error to be generated if you #include any code that is
   LGPL licensed.

::

   Mozilla Public License Version 2.0
   ==================================

   1. Definitions
   --------------

   1.1. "Contributor"
       means each individual or legal entity that creates, contributes to
       the creation of, or owns Covered Software.

   1.2. "Contributor Version"
       means the combination of the Contributions of others (if any) used
       by a Contributor and that particular Contributor's Contribution.

   1.3. "Contribution"
       means Covered Software of a particular Contributor.

   1.4. "Covered Software"
       means Source Code Form to which the initial Contributor has attached
       the notice in Exhibit A, the Executable Form of such Source Code
       Form, and Modifications of such Source Code Form, in each case
       including portions thereof.

   1.5. "Incompatible With Secondary Licenses"
       means

       (a) that the initial Contributor has attached the notice described
           in Exhibit B to the Covered Software; or

       (b) that the Covered Software was made available under the terms of
           version 1.1 or earlier of the License, but not also under the
           terms of a Secondary License.

   1.6. "Executable Form"
       means any form of the work other than Source Code Form.

   1.7. "Larger Work"
       means a work that combines Covered Software with other material, in
       a separate file or files, that is not Covered Software.

   1.8. "License"
       means this document.

   1.9. "Licensable"
       means having the right to grant, to the maximum extent possible,
       whether at the time of the initial grant or subsequently, any and
       all of the rights conveyed by this License.

   1.10. "Modifications"
       means any of the following:

       (a) any file in Source Code Form that results from an addition to,
           deletion from, or modification of the contents of Covered
           Software; or

       (b) any new file in Source Code Form that contains any Covered
           Software.

   1.11. "Patent Claims" of a Contributor
       means any patent claim(s), including without limitation, method,
       process, and apparatus claims, in any patent Licensable by such
       Contributor that would be infringed, but for the grant of the
       License, by the making, using, selling, offering for sale, having
       made, import, or transfer of either its Contributions or its
       Contributor Version.

   1.12. "Secondary License"
       means either the GNU General Public License, Version 2.0, the GNU
       Lesser General Public License, Version 2.1, the GNU Affero General
       Public License, Version 3.0, or any later versions of those
       licenses.

   1.13. "Source Code Form"
       means the form of the work preferred for making modifications.

   1.14. "You" (or "Your")
       means an individual or a legal entity exercising rights under this
       License. For legal entities, "You" includes any entity that
       controls, is controlled by, or is under common control with You. For
       purposes of this definition, "control" means (a) the power, direct
       or indirect, to cause the direction or management of such entity,
       whether by contract or otherwise, or (b) ownership of more than
       fifty percent (50%) of the outstanding shares or beneficial
       ownership of such entity.

   2. License Grants and Conditions
   --------------------------------

   2.1. Grants

   Each Contributor hereby grants You a world-wide, royalty-free,
   non-exclusive license:

   (a) under intellectual property rights (other than patent or trademark)
       Licensable by such Contributor to use, reproduce, make available,
       modify, display, perform, distribute, and otherwise exploit its
       Contributions, either on an unmodified basis, with Modifications, or
       as part of a Larger Work; and

   (b) under Patent Claims of such Contributor to make, use, sell, offer
       for sale, have made, import, and otherwise transfer either its
       Contributions or its Contributor Version.

   2.2. Effective Date

   The licenses granted in Section 2.1 with respect to any Contribution
   become effective for each Contribution on the date the Contributor first
   distributes such Contribution.

   2.3. Limitations on Grant Scope

   The licenses granted in this Section 2 are the only rights granted under
   this License. No additional rights or licenses will be implied from the
   distribution or licensing of Covered Software under this License.
   Notwithstanding Section 2.1(b) above, no patent license is granted by a
   Contributor:

   (a) for any code that a Contributor has removed from Covered Software;
       or

   (b) for infringements caused by: (i) Your and any other third party's
       modifications of Covered Software, or (ii) the combination of its
       Contributions with other software (except as part of its Contributor
       Version); or

   (c) under Patent Claims infringed by Covered Software in the absence of
       its Contributions.

   This License does not grant any rights in the trademarks, service marks,
   or logos of any Contributor (except as may be necessary to comply with
   the notice requirements in Section 3.4).

   2.4. Subsequent Licenses

   No Contributor makes additional grants as a result of Your choice to
   distribute the Covered Software under a subsequent version of this
   License (see Section 10.2) or under the terms of a Secondary License (if
   permitted under the terms of Section 3.3).

   2.5. Representation

   Each Contributor represents that the Contributor believes its
   Contributions are its original creation(s) or it has sufficient rights
   to grant the rights to its Contributions conveyed by this License.

   2.6. Fair Use

   This License is not intended to limit any rights You have under
   applicable copyright doctrines of fair use, fair dealing, or other
   equivalents.

   2.7. Conditions

   Sections 3.1, 3.2, 3.3, and 3.4 are conditions of the licenses granted
   in Section 2.1.

   3. Responsibilities
   -------------------

   3.1. Distribution of Source Form

   All distribution of Covered Software in Source Code Form, including any
   Modifications that You create or to which You contribute, must be under
   the terms of this License. You must inform recipients that the Source
   Code Form of the Covered Software is governed by the terms of this
   License, and how they can obtain a copy of this License. You may not
   attempt to alter or restrict the recipients' rights in the Source Code
   Form.

   3.2. Distribution of Executable Form

   If You distribute Covered Software in Executable Form then:

   (a) such Covered Software must also be made available in Source Code
       Form, as described in Section 3.1, and You must inform recipients of
       the Executable Form how they can obtain a copy of such Source Code
       Form by reasonable means in a timely manner, at a charge no more
       than the cost of distribution to the recipient; and

   (b) You may distribute such Executable Form under the terms of this
       License, or sublicense it under different terms, provided that the
       license for the Executable Form does not attempt to limit or alter
       the recipients' rights in the Source Code Form under this License.

   3.3. Distribution of a Larger Work

   You may create and distribute a Larger Work under terms of Your choice,
   provided that You also comply with the requirements of this License for
   the Covered Software. If the Larger Work is a combination of Covered
   Software with a work governed by one or more Secondary Licenses, and the
   Covered Software is not Incompatible With Secondary Licenses, this
   License permits You to additionally distribute such Covered Software
   under the terms of such Secondary License(s), so that the recipient of
   the Larger Work may, at their option, further distribute the Covered
   Software under the terms of either this License or such Secondary
   License(s).

   3.4. Notices

   You may not remove or alter the substance of any license notices
   (including copyright notices, patent notices, disclaimers of warranty,
   or limitations of liability) contained within the Source Code Form of
   the Covered Software, except that You may alter any license notices to
   the extent required to remedy known factual inaccuracies.

   3.5. Application of Additional Terms

   You may choose to offer, and to charge a fee for, warranty, support,
   indemnity or liability obligations to one or more recipients of Covered
   Software. However, You may do so only on Your own behalf, and not on
   behalf of any Contributor. You must make it absolutely clear that any
   such warranty, support, indemnity, or liability obligation is offered by
   You alone, and You hereby agree to indemnify every Contributor for any
   liability incurred by such Contributor as a result of warranty, support,
   indemnity or liability terms You offer. You may include additional
   disclaimers of warranty and limitations of liability specific to any
   jurisdiction.

   4. Inability to Comply Due to Statute or Regulation
   ---------------------------------------------------

   If it is impossible for You to comply with any of the terms of this
   License with respect to some or all of the Covered Software due to
   statute, judicial order, or regulation then You must: (a) comply with
   the terms of this License to the maximum extent possible; and (b)
   describe the limitations and the code they affect. Such description must
   be placed in a text file included with all distributions of the Covered
   Software under this License. Except to the extent prohibited by statute
   or regulation, such description must be sufficiently detailed for a
   recipient of ordinary skill to be able to understand it.

   5. Termination
   --------------

   5.1. The rights granted under this License will terminate automatically
   if You fail to comply with any of its terms. However, if You become
   compliant, then the rights granted under this License from a particular
   Contributor are reinstated (a) provisionally, unless and until such
   Contributor explicitly and finally terminates Your grants, and (b) on an
   ongoing basis, if such Contributor fails to notify You of the
   non-compliance by some reasonable means prior to 60 days after You have
   come back into compliance. Moreover, Your grants from a particular
   Contributor are reinstated on an ongoing basis if such Contributor
   notifies You of the non-compliance by some reasonable means, this is the
   first time You have received notice of non-compliance with this License
   from such Contributor, and You become compliant prior to 30 days after
   Your receipt of the notice.

   5.2. If You initiate litigation against any entity by asserting a patent
   infringement claim (excluding declaratory judgment actions,
   counter-claims, and cross-claims) alleging that a Contributor Version
   directly or indirectly infringes any patent, then the rights granted to
   You by any and all Contributors for the Covered Software under Section
   2.1 of this License shall terminate.

   5.3. In the event of termination under Sections 5.1 or 5.2 above, all
   end user license agreements (excluding distributors and resellers) which
   have been validly granted by You or Your distributors under this License
   prior to termination shall survive termination.

   ************************************************************************
   *                                                                      *
   *  6. Disclaimer of Warranty                                           *
   *  -------------------------                                           *
   *                                                                      *
   *  Covered Software is provided under this License on an "as is"       *
   *  basis, without warranty of any kind, either expressed, implied, or  *
   *  statutory, including, without limitation, warranties that the       *
   *  Covered Software is free of defects, merchantable, fit for a        *
   *  particular purpose or non-infringing. The entire risk as to the     *
   *  quality and performance of the Covered Software is with You.        *
   *  Should any Covered Software prove defective in any respect, You     *
   *  (not any Contributor) assume the cost of any necessary servicing,   *
   *  repair, or correction. This disclaimer of warranty constitutes an   *
   *  essential part of this License. No use of any Covered Software is   *
   *  authorized under this License except under this disclaimer.         *
   *                                                                      *
   ************************************************************************

   ************************************************************************
   *                                                                      *
   *  7. Limitation of Liability                                          *
   *  --------------------------                                          *
   *                                                                      *
   *  Under no circumstances and under no legal theory, whether tort      *
   *  (including negligence), contract, or otherwise, shall any           *
   *  Contributor, or anyone who distributes Covered Software as          *
   *  permitted above, be liable to You for any direct, indirect,         *
   *  special, incidental, or consequential damages of any character      *
   *  including, without limitation, damages for lost profits, loss of    *
   *  goodwill, work stoppage, computer failure or malfunction, or any    *
   *  and all other commercial damages or losses, even if such party      *
   *  shall have been informed of the possibility of such damages. This   *
   *  limitation of liability shall not apply to liability for death or   *
   *  personal injury resulting from such party's negligence to the       *
   *  extent applicable law prohibits such limitation. Some               *
   *  jurisdictions do not allow the exclusion or limitation of           *
   *  incidental or consequential damages, so this exclusion and          *
   *  limitation may not apply to You.                                    *
   *                                                                      *
   ************************************************************************

   8. Litigation
   -------------

   Any litigation relating to this License may be brought only in the
   courts of a jurisdiction where the defendant maintains its principal
   place of business and such litigation shall be governed by laws of that
   jurisdiction, without reference to its conflict-of-law provisions.
   Nothing in this Section shall prevent a party's ability to bring
   cross-claims or counter-claims.

   9. Miscellaneous
   ----------------

   This License represents the complete agreement concerning the subject
   matter hereof. If any provision of this License is held to be
   unenforceable, such provision shall be reformed only to the extent
   necessary to make it enforceable. Any law or regulation which provides
   that the language of a contract shall be construed against the drafter
   shall not be used to construe this License against a Contributor.

   10. Versions of the License
   ---------------------------

   10.1. New Versions

   Mozilla Foundation is the license steward. Except as provided in Section
   10.3, no one other than the license steward has the right to modify or
   publish new versions of this License. Each version will be given a
   distinguishing version number.

   10.2. Effect of New Versions

   You may distribute the Covered Software under the terms of the version
   of the License under which You originally received the Covered Software,
   or under the terms of any subsequent version published by the license
   steward.

   10.3. Modified Versions

   If you create software not governed by this License, and you want to
   create a new license for such software, you may create and use a
   modified version of this License if you rename the license and remove
   any references to the name of the license steward (except to note that
   such modified license differs from this License).

   10.4. Distributing Source Code Form that is Incompatible With Secondary
   Licenses

   If You choose to distribute Source Code Form that is Incompatible With
   Secondary Licenses under the terms of this version of the License, the
   notice described in Exhibit B of this License must be attached.

   Exhibit A - Source Code Form License Notice
   -------------------------------------------

     This Source Code Form is subject to the terms of the Mozilla Public
     License, v. 2.0. If a copy of the MPL was not distributed with this
     file, You can obtain one at http://mozilla.org/MPL/2.0/.

   If it is not possible or desirable to put the notice in a particular
   file, then You may include the notice in a location (such as a LICENSE
   file in a relevant directory) where a recipient would be likely to look
   for such a notice.

   You may add additional accurate notices of copyright ownership.

   Exhibit B - "Incompatible With Secondary Licenses" Notice
   ---------------------------------------------------------

     This Source Code Form is "Incompatible With Secondary Licenses", as
     defined by the Mozilla Public License, v. 2.0.

wise_enum
---------

Upstream: https://github.com/quicknir/wise_enum

Version 3.1.0. License: Boost Software License 1.0.

::

   Boost Software License - Version 1.0 - August 17th, 2003

   Permission is hereby granted, free of charge, to any person or organization
   obtaining a copy of the software and accompanying documentation covered by
   this license (the "Software") to use, reproduce, display, distribute,
   execute, and transmit the Software, and to prepare derivative works of the
   Software, and to permit third-parties to whom the Software is furnished to
   do so, all subject to the following:

   The copyright notices in the Software and this entire statement, including
   the above license grant, this restriction and the following disclaimer,
   must be included in all copies of the Software, in whole or in part, and
   all derivative works of the Software, unless such copies or derivative
   works are solely in the form of machine-executable object code generated by
   a source language processor.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT
   SHALL THE COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE
   FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, TORT OR OTHERWISE,
   ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
   DEALINGS IN THE SOFTWARE.

tl::expected
------------

Upstream: https://github.com/TartanLlama/expected

Version 1.3.1. License: CC0 1.0 Universal.

::

   Creative Commons Legal Code

   CC0 1.0 Universal

       CREATIVE COMMONS CORPORATION IS NOT A LAW FIRM AND DOES NOT PROVIDE
       LEGAL SERVICES. DISTRIBUTION OF THIS DOCUMENT DOES NOT CREATE AN
       ATTORNEY-CLIENT RELATIONSHIP. CREATIVE COMMONS PROVIDES THIS
       INFORMATION ON AN "AS-IS" BASIS. CREATIVE COMMONS MAKES NO WARRANTIES
       REGARDING THE USE OF THIS DOCUMENT OR THE INFORMATION OR WORKS
       PROVIDED HEREUNDER, AND DISCLAIMS LIABILITY FOR DAMAGES RESULTING FROM
       THE USE OF THIS DOCUMENT OR THE INFORMATION OR WORKS PROVIDED
       HEREUNDER.

   Statement of Purpose

   The laws of most jurisdictions throughout the world automatically confer
   exclusive Copyright and Related Rights (defined below) upon the creator
   and subsequent owner(s) (each and all, an "owner") of an original work of
   authorship and/or a database (each, a "Work").

   Certain owners wish to permanently relinquish those rights to a Work for
   the purpose of contributing to a commons of creative, cultural and
   scientific works ("Commons") that the public can reliably and without fear
   of later claims of infringement build upon, modify, incorporate in other
   works, reuse and redistribute as freely as possible in any form whatsoever
   and for any purposes, including without limitation commercial purposes.
   These owners may contribute to the Commons to promote the ideal of a free
   culture and the further production of creative, cultural and scientific
   works, or to gain reputation or greater distribution for their Work in
   part through the use and efforts of others.

   For these and/or other purposes and motivations, and without any
   expectation of additional consideration or compensation, the person
   associating CC0 with a Work (the "Affirmer"), to the extent that he or she
   is an owner of Copyright and Related Rights in the Work, voluntarily
   elects to apply CC0 to the Work and publicly distribute the Work under its
   terms, with knowledge of his or her Copyright and Related Rights in the
   Work and the meaning and intended legal effect of CC0 on those rights.

   1. Copyright and Related Rights. A Work made available under CC0 may be
   protected by copyright and related or neighboring rights ("Copyright and
   Related Rights"). Copyright and Related Rights include, but are not
   limited to, the following:

     i. the right to reproduce, adapt, distribute, perform, display,
        communicate, and translate a Work;
    ii. moral rights retained by the original author(s) and/or performer(s);
   iii. publicity and privacy rights pertaining to a person's image or
        likeness depicted in a Work;
    iv. rights protecting against unfair competition in regards to a Work,
        subject to the limitations in paragraph 4(a), below;
     v. rights protecting the extraction, dissemination, use and reuse of data
        in a Work;
    vi. database rights (such as those arising under Directive 96/9/EC of the
        European Parliament and of the Council of 11 March 1996 on the legal
        protection of databases, and under any national implementation
        thereof, including any amended or successor version of such
        directive); and
   vii. other similar, equivalent or corresponding rights throughout the
        world based on applicable law or treaty, and any national
        implementations thereof.

   2. Waiver. To the greatest extent permitted by, but not in contravention
   of, applicable law, Affirmer hereby overtly, fully, permanently,
   irrevocably and unconditionally waives, abandons, and surrenders all of
   Affirmer's Copyright and Related Rights and associated claims and causes
   of action, whether now known or unknown (including existing as well as
   future claims and causes of action), in the Work (i) in all territories
   worldwide, (ii) for the maximum duration provided by applicable law or
   treaty (including future time extensions), (iii) in any current or future
   medium and for any number of copies, and (iv) for any purpose whatsoever,
   including without limitation commercial, advertising or promotional
   purposes (the "Waiver"). Affirmer makes the Waiver for the benefit of each
   member of the public at large and to the detriment of Affirmer's heirs and
   successors, fully intending that such Waiver shall not be subject to
   revocation, rescission, cancellation, termination, or any other legal or
   equitable action to disrupt the quiet enjoyment of the Work by the public
   as contemplated by Affirmer's express Statement of Purpose.

   3. Public License Fallback. Should any part of the Waiver for any reason
   be judged legally invalid or ineffective under applicable law, then the
   Waiver shall be preserved to the maximum extent permitted taking into
   account Affirmer's express Statement of Purpose. In addition, to the
   extent the Waiver is so judged Affirmer hereby grants to each affected
   person a royalty-free, non transferable, non sublicensable, non exclusive,
   irrevocable and unconditional license to exercise Affirmer's Copyright and
   Related Rights in the Work (i) in all territories worldwide, (ii) for the
   maximum duration provided by applicable law or treaty (including future
   time extensions), (iii) in any current or future medium and for any number
   of copies, and (iv) for any purpose whatsoever, including without
   limitation commercial, advertising or promotional purposes (the
   "License"). The License shall be deemed effective as of the date CC0 was
   applied by Affirmer to the Work. Should any part of the License for any
   reason be judged legally invalid or ineffective under applicable law, such
   partial invalidity or ineffectiveness shall not invalidate the remainder
   of the License, and in such case Affirmer hereby affirms that he or she
   will not (i) exercise any of his or her remaining Copyright and Related
   Rights in the Work or (ii) assert any associated claims and causes of
   action with respect to the Work, in either case contrary to Affirmer's
   express Statement of Purpose.

   4. Limitations and Disclaimers.

    a. No trademark or patent rights held by Affirmer are waived, abandoned,
       surrendered, licensed or otherwise affected by this document.
    b. Affirmer offers the Work as-is and makes no representations or
       warranties of any kind concerning the Work, express, implied,
       statutory or otherwise, including without limitation warranties of
       title, merchantability, fitness for a particular purpose, non
       infringement, or the absence of latent or other defects, accuracy, or
       the present or absence of errors, whether or not discoverable, all to
       the greatest extent permissible under applicable law.
    c. Affirmer disclaims responsibility for clearing rights of other persons
       that may apply to the Work or any use thereof, including without
       limitation any person's Copyright and Related Rights in the Work.
       Further, Affirmer disclaims responsibility for obtaining any necessary
       consents, permissions or other rights required for any use of the
       Work.
    d. Affirmer understands and acknowledges that Creative Commons is not a
       party to this document and has no duty or obligation with respect to
       this CC0 or use of the Work.

NamedType
---------

Upstream: https://github.com/joboccara/NamedType

Pinned to commit ``76668ab``. License: MIT.

::

   MIT License

   Copyright (c) 2017 Jonathan Boccara

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.

Dependencies installed by the local container build
====================================================

``container/Dockerfile`` is a build recipe included in this source release.
NVIDIA does not distribute the resulting container image as part of this
release. The following packages are downloaded when a user builds it locally.

Python packages
---------------

Installed with ``pip`` by ``container/Dockerfile``.

============= ======== ============================ =========================================
Package       Version  License                      Upstream
============= ======== ============================ =========================================
cuda-python   12.9.0   NVIDIA Software License      https://github.com/NVIDIA/cuda-python
cupy-cuda12x  13.4.1   MIT                          https://github.com/cupy/cupy
numpy         (dep.)   BSD 3-Clause                 https://github.com/numpy/numpy
pyarrow       20.0.0   Apache-2.0                   https://github.com/apache/arrow
pyyaml        6.0.2    MIT                          https://github.com/yaml/pyyaml
pybind11      3.0.1    BSD 3-Clause                 https://github.com/pybind/pybind11
pytest        8.3.5    MIT                          https://github.com/pytest-dev/pytest
============= ======== ============================ =========================================

Ubuntu packages
---------------

Installed with ``apt`` from the Ubuntu 24.04 archives; licensed under their
respective upstream terms as recorded in ``/usr/share/doc/<package>/copyright``
inside the locally built image.

- gRPC (``libgrpc++-dev``) — Apache-2.0
- Protocol Buffers (``libprotobuf-dev``, ``protobuf-compiler``, ``protobuf-compiler-grpc``) — BSD 3-Clause
- zlib (``zlib1g-dev``) — zlib License
- libpcap (``libpcap-dev``) — BSD 3-Clause
- CPython 3.12 (``python3-dev``, ``python3-pip``) — Python Software Foundation License
  (`license text <https://docs.python.org/3.12/license.html>`_)
- TensorRT (``libnvinfer-dev``, ``libnvonnxparsers-dev``) — NVIDIA Software License Agreement
- GCC 12 toolchain, CMake, Ninja, ccache, autotools, git — GPL / BSD / MIT (build tools only; not linked into shipped artifacts)
