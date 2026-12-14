# Сторонние библиотеки

Проект использует следующие открытые компоненты. Условия лицензий действуют на
сами библиотеки и модели; аудио, которое вы загружаете, должно быть у вас
законно.

| Компонент | Лицензия | Назначение |
|---|---|---|
| [basic-pitch](https://github.com/spotify/basic-pitch) (Spotify) | Apache-2.0 | Нейросетевая транскрибация аудио в MIDI |
| [Demucs](https://github.com/facebookresearch/demucs) (Meta) | MIT | Разделение аудио на дорожки |
| [Streamlit](https://streamlit.io/) | Apache-2.0 | Веб-интерфейс |
| [PyTorch](https://pytorch.org/) | BSD-3-Clause | Инференс Demucs, CUDA |
| [NumPy](https://numpy.org/) / [SciPy](https://scipy.org/) | BSD-3-Clause | Обработка сигнала и синтез |
| [librosa](https://librosa.org/) | ISC | Оценка темпа, резервный `pyin` |
| [pretty_midi](https://github.com/craffel/pretty-midi) | MIT | Экспорт `.mid` |
| [soundfile](https://github.com/bastibe/python-soundfile) | BSD-3-Clause | Чтение и запись WAV/MP3 |
| [pydub](https://github.com/jiaaro/pydub) | MIT | Подготовка аудио |
| [onnxruntime](https://onnxruntime.ai/) | MIT | Бэкенд basic-pitch на Windows |
| [tflite-runtime](https://www.tensorflow.org/lite) | Apache-2.0 | Бэкенд basic-pitch на Linux |

Модель `basic-pitch` распространяется Spotify; модель `htdemucs` — Meta.
Перед коммерческим использованием проверьте условия выбранных компонентов.
