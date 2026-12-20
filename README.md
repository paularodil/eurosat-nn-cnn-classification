# Clasificación de imágenes de satélite EuroSAT: red densa, CNN propia y transfer learning

**De una red densa a una ResNet50 con fine-tuning: tres enfoques para clasificar 10 tipos de uso del suelo en imágenes de satélite, con un estudio experimental completo de cada decisión de diseño.**

Este repositorio reúne dos prácticas de aprendizaje profundo sobre el mismo problema, el dataset **EuroSAT** (imágenes RGB de 64×64 píxeles del satélite Sentinel-2, 10 clases):

1. **Red neuronal densa** (`eurosat_red_densa.ipynb`): se parte de imágenes aplanadas y se estudia cómo influyen la arquitectura, el batch size, el optimizador, el learning rate y las técnicas de regularización.
2. **Redes convolucionales** (`eurosat_cnn_transfer_learning.ipynb`): se diseña una CNN propia desde cero y después se adaptan cinco redes preentrenadas en ImageNet mediante *feature extraction* y *fine-tuning*.

El trabajo no se limita a entrenar modelos: cada experimento cambia **un solo factor cada vez**, se compara con una referencia, se discute el resultado y se documentan las limitaciones. La selección de configuraciones se hace solo con validación y el conjunto de test se usa **una única vez** por modelo final.

## Tabla de contenidos

1. [Resultados principales](#resultados-principales)
2. [Datos](#datos)
3. [Práctica 1: red neuronal densa](#práctica-1-red-neuronal-densa)
4. [Práctica 2: CNN y transfer learning](#práctica-2-cnn-y-transfer-learning)
5. [Análisis de errores](#análisis-de-errores)
6. [Estructura del repositorio](#estructura-del-repositorio)
7. [Instalación](#instalación)
8. [Uso](#uso)
9. [Reproducibilidad](#reproducibilidad)
10. [Limitaciones](#limitaciones)
11. [Referencias](#referencias)
12. [Autores](#autores)
13. [Licencia](#licencia)

## Resultados principales

Evaluación final de cada modelo sobre las **4.050 imágenes de test**, usadas una sola vez y solo con la configuración ya cerrada:

| Enfoque | Modelo final | Accuracy en test | Pérdida en test | Errores |
|---|---|---:|---:|---:|
| Red densa (P1) | MLP 256-128-64 con data augmentation | 66,91 % | 0,9305 | |
| CNN propia (P2) | CNN de 4 bloques, average pooling, `GlobalAveragePooling2D`, augmentation `d4` y dropout 0,3 (422.602 parámetros) | 95,46 % | 0,1463 | 184 |
| Transfer learning (P2) | ResNet50 preentrenada con fine-tuning del 50 % de la base y augmentation `d4` | **98,49 %** | **0,0559** | **61** |

> **Nota:** la práctica 1 y la práctica 2 usan particiones del mismo tamaño y con la misma estratificación, pero con imágenes distintas (ver [Datos](#datos)). La comparación entre las dos prácticas es, por tanto, orientativa. Las comparaciones dentro de la práctica 2 (CNN propia frente a ResNet50) sí son directas.

Los tres resultados cuentan una historia clara:

- **De la red densa a la CNN, +28,6 puntos de accuracy.** Aplanar la imagen destruye su estructura espacial. Una CNN pequeña, con menos parámetros que la red densa de la P1, la aprovecha mucho mejor.
- **Dentro de la CNN propia, casi toda la mejora viene de la arquitectura**, no de la regularización ni de la optimización: pasar de 3 a 4 bloques y sustituir `Flatten` por `GlobalAveragePooling2D` aporta 10,4 de los 12,8 puntos ganados en validación.
- **Con transfer learning, +3,0 puntos más en test** (98,49 % frente a 95,46 %), y lo que más aporta es **descongelar la base**: pasar de *feature extraction* a *fine-tuning* del 50 % de las capas sube la accuracy de validación de 95,51 % a 98,12 %.

En los tres casos el resultado en test es coherente con el de validación (diferencias de 0,1 a 0,9 puntos), lo que indica que la selección de configuraciones no ha sobreajustado a la validación de forma apreciable.

## Datos

Se utiliza **EuroSAT (versión RGB)**: 27.000 imágenes de 64×64 píxeles etiquetadas en 10 clases de uso y cobertura del suelo.

| Propiedad | Valor |
|---|---|
| Imágenes | 27.000 (RGB, 64 × 64 px) |
| Clases (10) | `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake` |
| Partición | 70 % entrenamiento (18.900) · 15 % validación (4.050) · 15 % test (4.050) |
| Estratificación | Misma proporción de cada clase en los tres conjuntos |
| Semilla | `312` |
| Normalización | División entre 255 → `float32` en [0, 1] |
| Etiquetas | Codificación one-hot |

Las dos prácticas usan una partición del **mismo tamaño y con la misma estratificación**, pero **no son exactamente las mismas imágenes**: la práctica 1 baraja con el generador global de NumPy (`np.random.seed(312)`) y la práctica 2 con un generador propio (`np.random.default_rng(312)`). Dentro de cada práctica (incluida la parte de transfer learning de la práctica 2) todos los modelos comparten partición, así que sus resultados son directamente comparables entre sí. La comparación entre la práctica 1 y la 2 es orientativa: ambas se evalúan sobre 4.050 imágenes de test con la misma proporción de clases, pero no es una comparación pareada sobre las mismas imágenes.

**Los datos no se incluyen en este repositorio.** Descárgalos en uno de estos enlaces (ver [Instalación](#instalación)):

- Zenodo: <https://zenodo.org/records/7711810>
- Repositorio original: <https://github.com/phelber/eurosat>

## Práctica 1: red neuronal densa

**Notebook:** [`eurosat_red_densa.ipynb`](eurosat_red_densa.ipynb)

Las imágenes se aplanan en vectores de 12.288 valores (64 × 64 × 3) y se clasifican con redes `Sequential` de capas densas (ReLU en las ocultas y softmax en la salida). Pérdida: `CategoricalCrossentropy`. Métrica: accuracy.

El estudio sigue una cadena de decisiones. En cada paso se fija el factor ganador antes de pasar al siguiente:

| Fase | Qué se compara | Decisión |
|---|---|---|
| Arquitectura | 7 redes: 256 · 128-64 · 256-128 · 512-256 · 256-128-64 · 512-256-128 · 256-128-64-32 | **256-128-64** (menor pérdida de validación, 1,0542). Una cuarta capa no mejora y las redes de 512 duplican los parámetros |
| Batch size | 32, 64, 128, 256 | **128**: mejor pérdida y casi el doble de rápido que 64 |
| Optimizador | SGD, SGD con momentum, AdaGrad, RMSprop, Adam | **Adam** (lr = 0,001). Se repitió el estudio con 150 épocas porque el tope de 75 penalizaba a SGD, RMSprop y AdaGrad |
| Learning rate | 0,0001 · 0,0005 · 0,001 · 0,002 | **0,001** |
| Early stopping | Paciencia 5, 10, 15, 20 | **15**: mismo resultado que 20 con menos épocas |
| Regularización | L1, L2, dropout y data augmentation | **Data augmentation** (volteo horizontal + traslaciones) |

### Comparación de arquitecturas (validación, Adam, batch 128, 75 épocas)

| Modelo | Parámetros | Val loss | Val acc | Train acc |
|---|---:|---:|---:|---:|
| **256-128-64** | 3.187.786 | **1,0542** | **63,58 %** | 69,56 % |
| 512-256-128 | 6.457.482 | 1,0614 | 62,86 % | 67,04 % |
| 256-128-64-32 | 3.189.546 | 1,0620 | 63,06 % | 68,84 % |
| 512-256 | 6.425.866 | 1,0828 | 62,86 % | 66,88 % |
| 256-128 | 3.180.170 | 1,1205 | 61,53 % | 64,45 % |
| 128-64 | 1.581.898 | 1,1751 | 59,38 % | 63,34 % |
| 256 | 3.148.554 | 1,2960 | 54,96 % | 61,67 % |

La red de una sola capa es la peor aunque tiene casi los mismos parámetros que la ganadora: el problema es la **falta de profundidad**, no el número de parámetros.

### Efecto de la regularización (sobre el modelo base)

| Técnica | Configuración | Val acc | ¿Mejora? |
|---|---|---:|---|
| Sin regularización | Referencia | 63,58 % | |
| Early stopping | Paciencia 15 | 63,58 % | Mismo resultado en menos tiempo |
| L1 | α = 1e-5 | 64,79 % | No concluyente (±1 punto es ruido con una sola ejecución) |
| L2 | α = 1e-4 | 64,27 % | No concluyente |
| Dropout | Tasa 0,1 | 60,12 % | No: infraajuste, y empeora al subir la tasa |
| **Data augmentation** | Volteo + traslación | **67,85 %** | **Sí: +4,27 puntos y la pérdida baja de 1,0542 a 0,9079** |

Con penalizaciones L1 o L2 altas la red deja de aprender (11,11 % de accuracy con L1 y α ≥ 1e-2, equivalente a azar entre 10 clases). La pérdida de los modelos con L1 y L2 incluye el término de penalización, por lo que no es directamente comparable con la de la referencia.

**Resultado en test del modelo final: 66,91 %** de accuracy y 0,9305 de pérdida, frente al 67,85 % y 0,9079 de validación.

## Práctica 2: CNN y transfer learning

**Notebook:** [`eurosat_cnn_transfer_learning.ipynb`](eurosat_cnn_transfer_learning.ipynb)

### Parte A: CNN diseñada desde cero

Punto de partida: 3 bloques `Conv2D(3×3, same) + ReLU + MaxPooling` con 32-64-128 filtros, `Flatten`, `Dense(128)` y `Dense(10, softmax)`, con Adam (lr = 1e-3), batch 64 y early stopping. Después se varía **un factor cada vez**:

| Factor | Variantes estudiadas |
|---|---|
| Profundidad | 2, 3, 4 y 5 bloques |
| Convoluciones por bloque | 1 y 2 |
| Número de filtros | 16-128, 32-256 y 64-512 |
| Tamaño del kernel | 3×3 y 5×5 |
| Pooling y transición a las densas | Max y average pooling, `Flatten` y `GlobalAveragePooling2D` |
| Regularización | Dropout, L1, L2, `BatchNormalization` y data augmentation |
| Data augmentation | Rotación y zoom originales, `d4`, rotación ±72° y una variante suave |
| Combinaciones | Las técnicas que mejoraron por separado, probadas juntas |
| Optimización | Optimizador, learning rate y batch size |

La augmentation **`d4`** aplica espejos aleatorios y rotaciones de 0°, 90°, 180° y 270° (las 8 simetrías del cuadrado), sin interpolar ni rellenar bordes, por lo que no deforma la imagen.

#### De dónde viene la mejora

| Etapa | Modelo | Val acc | Mejora |
|---|---|---:|---:|
| Modelo base (3 bloques, `Flatten`) | `base` | 82,89 % | |
| 4 bloques | `prof_4bloques` | 87,46 % | +4,57 |
| Average pooling + `GlobalAveragePooling2D` | `pool_avg_global` | 93,31 % | +5,85 |
| Data augmentation `d4` | `extra_aug_d4_p30` | 95,23 % | +1,92 |
| Dropout 0,3 | `comb_d4_drop0.3_p30` | **95,73 %** | +0,50 |
| Optimización (optimizador, lr, batch) | | 95,73 % | 0 |

Conclusiones del estudio:

- **La arquitectura aportó la mayor parte de la mejora.** `GlobalAveragePooling2D` fue el mejor cambio individual: sube la accuracy, reduce los parámetros de 914 k a 423 k y baja el sobreajuste.
- **Más capacidad no mejoró nada.** Más bloques, más filtros, más convoluciones por bloque y kernel 5×5 dieron peor resultado o más sobreajuste.
- **No toda la regularización ayudó.** Solo `d4` y el dropout mejoraron. L1, L2 y `BatchNorm` empeoraron la referencia.
- **El resultado del data augmentation depende de cómo se plantee.** El augmentation original (rotación de ±36° y zoom) dio 87,01 %. Con `d4`, que no interpola, se llega a 95,23 %.
- **La optimización no mejoró lo que ya había:** Adam con lr = 1e-3 y batch 64 resultaron los mejores valores probados.

**Modelo final de la CNN propia (`comb_d4_drop0.3_p30`):** 4 bloques (32-64-128-256), average pooling, `GlobalAveragePooling2D`, `Dense(128)`, `d4` y dropout 0,3, con **422.602 parámetros**. Test: **95,46 %** de accuracy y 0,1463 de pérdida (184 errores).

### Parte B: redes preentrenadas (transfer learning)

Se evalúan cinco arquitecturas de `keras.applications`, preentrenadas en ImageNet, con dos estrategias:

| Red | Característica principal |
|---|---|
| **VGG16** | Bloques de convoluciones 3×3, sencilla pero con muchos parámetros |
| **ResNet50** | Conexiones residuales que facilitan entrenar redes profundas |
| **MobileNetV2** | Convoluciones separables, diseñada para ser ligera |
| **EfficientNetB0** | Escalado compuesto de profundidad, anchura y resolución |
| **DenseNet121** | Cada capa se conecta con todas las anteriores |

- **Feature extraction (FE):** se congela la base y solo se entrena el clasificador (`GlobalAveragePooling2D`, `Dense(128)`, `Dropout`, `Dense(10)`).
- **Fine-tuning (FT):** se parte de los pesos del FE, se descongela una fracción final de la base y se continúa con un learning rate menor. Las capas `BatchNormalization` permanecen congeladas.

**Preparación.** Las imágenes de 64×64 se redimensionan a **128×128 dentro del modelo** (capa `Resizing`) y se preprocesan con la función propia de cada red. No se usa 224×224 por limitaciones de memoria al hacer fine-tuning de las redes más pesadas (la GPU utilizada tiene 6 GB).

#### Feature extraction frente a fine-tuning del 20 % (validación)

| Red | FE (val acc) | FT 20 % (val acc) |
|---|---:|---:|
| **ResNet50** | **95,51 %** | 96,67 % |
| EfficientNetB0 | 94,27 % | 96,22 % |
| MobileNetV2 | 92,81 % | 95,60 % |
| VGG16 | 92,72 % | 95,90 % |
| DenseNet121 | 92,57 % | 96,74 % |

El fine-tuning mejora a las cinco redes y **reduce las diferencias entre ellas**. ResNet50 se eligió por su menor pérdida y el resto de la experimentación se hizo solo sobre ella.

#### Fracción descongelada y learning rate (ResNet50)

| Fracción descongelada | Val acc (según learning rate) |
|---|---|
| 10 % | 96,10 – 96,35 % |
| 20 % | 96,10 – 96,84 % |
| **50 %** | **98,12 – 98,35 %** |
| 100 % | 97,14 – 98,17 % |

Descongelar hasta el 50 % de la base es la mejora más grande de toda la parte B. Con el 100 % no se gana nada y cuesta más. Con el 20 % de la base, un learning rate de 1e-3 resultó inestable (la pérdida de validación llegó a superar 0,5).

#### Regularización y augmentation (ResNet50)

Dropout y L2 empatan o empeoran, porque la red ya generaliza bien (diferencia entre entrenamiento y validación de entre 1,5 y 1,8 %). La augmentation `d4` mejora la pérdida (de 0,0663 a 0,0572), aunque la accuracy apenas cambia.

**Modelo final preentrenado (`ResNet50_FT50_aug`):** ResNet50 con el 50 % final de la base descongelado, `BatchNormalization` congelada, lr = 3e-5, augmentation `d4`, `GlobalAveragePooling2D` y `Dense(128)`, sin dropout ni L2. Test: **98,49 %** de accuracy y 0,0559 de pérdida (61 errores).

### Comparación final en test

| Modelo | Val loss | Val acc | Test loss | Test acc | Errores |
|---|---:|---:|---:|---:|---:|
| CNN personalizada | 0,1389 | 95,73 % | 0,1463 | 95,46 % | 184 |
| ResNet50 preentrenada | 0,0572 | 98,35 % | 0,0559 | **98,49 %** | **61** |

La ResNet50 gana por una diferencia que supera con claridad el posible ruido. La CNN propia, con 422 mil parámetros frente a los 21 millones que se entrenan en la ResNet50, logra un rendimiento alto con un modelo mucho más pequeño. Es una alternativa razonable si importan el coste o el tamaño.

## Análisis de errores

**CNN propia.** Las clases mejor clasificadas son `Residential`, `Forest` y `SeaLake`, con texturas y colores muy característicos. Las que más se confunden son `HerbaceousVegetation` y `PermanentCrop` (35 errores entre ambas), lo que es razonable porque a 64×64 píxeles comparten colores y patrones. También hay confusiones entre `Highway`, `Industrial` y `River` (por su forma alargada) y entre `Industrial` y `Residential`.

**ResNet50.** Con solo 61 errores, las confusiones están muy repartidas. La pareja más confundida es `Highway` con `River` (10 errores entre ambas), seguida de cultivos y pastos: `AnnualCrop` con `Pasture` (8) y con `PermanentCrop` (8), y `HerbaceousVegetation` con `PermanentCrop` (7).

En ambos casos los errores se concentran en **clases visualmente parecidas**, no en fallos aleatorios.

## Estructura del repositorio

```
.
├── eurosat_red_densa.ipynb                  # Práctica 1: red neuronal densa
├── eurosat_cnn_transfer_learning.ipynb      # Práctica 2: CNN propia y transfer learning
├── EuroSAT_RGB/                             # Dataset (no incluido, ver Instalación)
├── .gitignore
├── LICENSE
└── README.md
```

## Instalación

**1. Clona el repositorio**

```bash
git clone https://github.com/paularodil/eurosat-nn-cnn-classification.git
cd eurosat-nn-cnn-classification
```

**2. Crea un entorno virtual e instala las dependencias**

```bash
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install tensorflow numpy matplotlib jupyter
```

| Librería | Uso |
|---|---|
| `tensorflow` (con `keras`) | Modelos, entrenamiento y redes preentrenadas (`keras.applications`) |
| `numpy` | Manejo de arrays |
| `matplotlib` | Curvas de entrenamiento y visualizaciones |
| `jupyter` | Ejecución de los notebooks |

Se recomienda una **GPU** para la parte B de la práctica 2. Las prácticas se ejecutaron con una **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB)**, y con ella las configuraciones de fine-tuning de ResNet50 con el 50 % de la base tardan entre unos 15 y 50 minutos cada una.

**Entorno utilizado:** Python 3.12.3

**3. Descarga el dataset**

Descarga EuroSAT (versión RGB) desde [Zenodo](https://zenodo.org/records/7711810) o desde el [repositorio original](https://github.com/phelber/eurosat) y descomprímelo de forma que la carpeta `EuroSAT_RGB` (con una subcarpeta por clase) quede **en el mismo directorio que los notebooks**:

```
EuroSAT_RGB/
├── AnnualCrop/
├── Forest/
├── HerbaceousVegetation/
├── Highway/
├── Industrial/
├── Pasture/
├── PermanentCrop/
├── Residential/
├── River/
└── SeaLake/
```

Si el dataset está en otra ruta, basta con cambiar la variable `RUTA` en la celda de carga de cada notebook.

## Uso

```bash
jupyter lab
```

Abre cada notebook y ejecuta las celdas en orden. Cada uno está organizado así:

| Notebook | Contenido |
|---|---|
| **`eurosat_red_densa`** | 1. Preprocesado · 2. Arquitecturas, batch size, optimizadores, learning rate, early stopping y regularización (L1, L2, dropout, augmentation) · 3. Discusión y evaluación en test |
| **`eurosat_cnn_transfer_learning`** | 1. Preprocesado · 2. CNN personalizada (2.1-2.14) · 3. CNN preentrenada (3.1-3.10) y comparación final en test |

> **Nota:** muchos entrenamientos son costosos (el fine-tuning y algunas CNN tardan decenas de minutos). Los notebooks indican el tiempo de cada modelo, pero esos tiempos dependen del hardware y solo son orientativos.

## Reproducibilidad

- **Semilla fija:** `312` para la partición, la inicialización de los modelos y la aleatoriedad de las transformaciones.
- **Partición estratificada y fija dentro de cada práctica.** Ambas usan la semilla `312`, pero con generadores distintos, así que las imágenes de cada conjunto no coinciden entre la práctica 1 y la 2.
- **Test intacto:** el conjunto de test solo se usa para evaluar los modelos finales, una única vez y sin reajustar nada después.
- **Reanudación con `pickle`:** en la práctica 2 los resultados de cada entrenamiento se guardan en disco para poder retomar la ejecución si el kernel falla. Por eso pueden aparecer carpetas como `checkpoints_p2/`, `checkpoints_pre/` y `pesos_pre/`, que no se incluyen en el repositorio. **Si ya existen, el notebook carga los resultados en lugar de reentrenar**: bórralas para repetir los entrenamientos desde cero.
- **Tiempos en las tablas:** pueden diferir de los de las celdas ejecutadas, porque algunos fallos de kernel obligaron a repetir ejecuciones. Los tiempos dependen además del hardware.

## Limitaciones

- **Particiones distintas entre la práctica 1 y la 2.** Mismo tamaño y estratificación, pero distintas imágenes en cada conjunto, por lo que la comparación entre ambas prácticas no es pareada.
- **Una sola ejecución y una sola semilla por configuración.** Las diferencias pequeñas (del orden de 0,5 a 1 punto de accuracy) pueden deberse al azar.
- **Selección sobre validación.** La misma partición de validación sirve para elegir la configuración y la mejor época, por lo que sus cifras son algo optimistas. Por eso se reserva el test para la evaluación final.
- **Búsqueda secuencial.** Cada factor se fija antes de estudiar el siguiente, así que no se exploran interacciones entre ellos.
- **Configuraciones de entrenamiento no idénticas entre estudios.** En la práctica 2, la CNN propia usa paciencia 15 o 30 y las redes preentrenadas paciencia 10, por lo que parte de las comparaciones mezclan el efecto de la técnica con el de entrenar más tiempo.
- **Solo ResNet50 se optimizó a fondo** en la parte B. Las otras cuatro redes se compararon únicamente con fine-tuning del 20 % y lr = 1e-4, así que no se sabe si otra red habría alcanzado también un 98 %.
- **Resolución de 128×128** en lugar de 224×224 por memoria.
- **Las pérdidas con L1 y L2 no son comparables** con las del resto, porque incluyen el término de penalización.

## Referencias

- Helber, P., Bischke, B., Dengel, A. y Borth, D. (2019). EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 12(7), 2217-2226.
- He, K., Zhang, X., Ren, S. y Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Kingma, D. P. y Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR*.

## Autores

- **Paula Rodil Lamas** · [@paularodil](https://github.com/paularodil)

Universidade da Coruña (UDC).

## Licencia

Distribuido bajo licencia **MIT**. Consulta el archivo [`LICENSE`](LICENSE) para más información.

El dataset EuroSAT pertenece a sus autores y se rige por sus propios términos de uso.
