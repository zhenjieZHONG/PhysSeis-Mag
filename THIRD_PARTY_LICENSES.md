# Third-Party Licenses and Attributions

This repository is licensed under the MIT License (see `LICENSE`) and incorporates or adapts code from the following open-source projects:

---

## 1. SeisT

- **Source**: https://github.com/senli1073/SeisT
- **Affected files**: `models/seist.py`, `models/_factory.py`, `models/loss.py`, `datasets/`, `training/`, `utils/`, `config.py`, `main.py`
- **License**: MIT License
- **Copyright**: Copyright (c) 2023 S.Li et al.

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

---

## 2. EQTransformer

- **Source**: https://github.com/smousavi05/EQTransformer
- **Affected files**: `training/preprocess.py` (`_normalize`, `_adjust_amplitude`, `_scale_amplitude`, `_pre_emphasis`)
- **License**: MIT License
- **Copyright**: Copyright (c) 2020-2025 S.Mostafa Mousavi

(Licensed under the MIT License; terms reproduced above.)

---

## 3. BMC (`detect_peaks.py`)

- **Source**: https://github.com/BMClab/BMC (formerly https://github.com/demotu/BMC; `functions/detect_peaks.py`)
- **Affected files**: `training/postprocess.py` (`_detect_peaks`)
- **License**: MIT License (applicable to software code)
- **Author**: Marcos Duarte

(Licensed under the MIT License; terms reproduced above.)

---

## 4. TensorFlow Models (`_make_divisible`)

- **Source**: https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
- **Affected files**: `models/seist.py` (`_make_divisible`, adapted from the original implementation)
- **License**: Apache License, Version 2.0 (full text: https://www.apache.org/licenses/LICENSE-2.0)
- **Copyright**: Copyright 2018 The TensorFlow Authors. All Rights Reserved.

> Licensed under the Apache License, Version 2.0 (the "License");
> you may not use this file except in compliance with the License.
> You may obtain a copy of the License at
>
>     http://www.apache.org/licenses/LICENSE-2.0
>
> Unless required by applicable law or agreed to in writing, software
> distributed under the License is distributed on an "AS IS" BASIS,
> WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
> See the License for the specific language governing permissions and
> limitations under the License.
