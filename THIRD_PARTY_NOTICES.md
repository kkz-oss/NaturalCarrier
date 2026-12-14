# Attribution and third-party software

This reference implementation adapts selected watermarking routines developed
in the EaaW-based image-classification codebase. The upstream EaaW project
carries the MIT notice reproduced below. The adaptations cover anchor selection,
slot and loss calculations, shadow distillation, voting and the interleaved
extended Hamming codec. The standalone implementation adds a command-line
interface, an owner record format, private layout generation, torchvision
adapters, a synthetic example and tests. The [project license](LICENSE)
covers the Natural Carrier implementation. The original MIT notice for
the adapted routines appears below.

## External dependencies

Python, PyTorch and torchvision are installed separately, not redistributed
here. The tested PyTorch distribution identifies BSD-3-Clause and includes
its own LICENSE and NOTICE files. The torchvision distribution includes its
own BSD license. The adapters call torchvision's model constructors; the
library source, datasets and model weights are not bundled. Check the terms
of any models and data you supply.

## Upstream EaaW notice

MIT License

Copyright (c) 2024 Shuo Shao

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
