# Clasificación jerárquica de malezas con CNN y transfer learning (DeepWeeds)

Proyecto final del curso **Fundamentos de Deep Learning** (Universidad de Antioquia, 2026-2), desarrollado también como parte de mi portafolio profesional y académico.

En la actualidad, gran parte del herbicida que se usa en la agricultura extensiva se aplica de forma generalizada, rociando por igual la maleza y la vegetación nativa que la rodea. Una alternativa son los robots de aspersión selectiva, que toman una foto, reconocen la especie y rocían solo donde hace falta. Pues bien, este proyecto aborda justamente esa parte de percepción: **clasificar especies de maleza en imágenes RGB tomadas en campo**, usando redes convolucionales y transfer learning (Módulo 4). Vale aclarar que el mismo tipo de problema, reconocer visualmente un material en terreno con condiciones de luz y fondo cambiantes, aparece en otros sectores como la minería, por ejemplo a la hora de clasificar material.

## Video explicativo

▶ **[Ver el video en YouTube](https://youtu.be/HecrvsUlOfc)**

## Estado del proyecto

- [x] **Entrega 1**: contexto, objetivo de ML, dataset y métricas (`ENTREGA1.PDF`).
- [x] **Entrega 2**: cinco cuadernos reproducibles, informe final (`INFORME_PROYECTO.PDF`) y video explicativo.

## ¿Qué se hizo?

El dataset tiene un desbalance fuerte: más de la mitad de las fotos son de la clase Negative, es decir, no tienen ninguna maleza objetivo. Siguiendo la recomendación del docente, se planteó un **sistema jerárquico de dos etapas**: la primera decide si hay maleza y la segunda identifica cuál de las ocho especies es. Básicamente, la hipótesis era que el desbalance no estaba entre las especies, sino en haber metido en una sola clase todo lo que no es maleza; al separar el problema, el ratio de desbalance pasa de 9.02 a 1.08 y 1.11.

El trabajo avanzó en iteraciones, cambiando una sola cosa a la vez:

1. **Línea base**: una CNN pequeña entrenada desde cero, con pesos de clase.
2. **Sistema jerárquico**: dos etapas con redes preentrenadas en ImageNet, comparando tres backbones ligados a los trabajos citados (ResNet-50, EfficientNet-B0 y MobileNetV2), con el umbral de la primera etapa elegido en validación.
3. **Ablación**: el mismo ResNet-50 como clasificador plano de nueve clases, con y sin pesos de clase, para separar lo que aporta el transfer learning de lo que aporta la jerarquía.

## Resultados principales

Conjunto de prueba de la partición oficial 0. La métrica principal es el **F1 macro**, que le da el mismo peso a cada clase.

| Sistema | Backbone | F1 macro | Exactitud | Malezas perdidas | Falsas alarmas |
|---|---|---|---|---|---|
| Línea base, plana, con pesos | CNN desde cero | 0.414 | 39.9 % | 4.3 % | 74.9 % |
| Plano, sin pesos | ResNet-50 | 0.877 | 90.8 % | 7.4 % | 5.4 % |
| Plano, con pesos | ResNet-50 | 0.853 | 87.0 % | 4.1 % | 15.5 % |
| Jerárquico | ResNet-50 | 0.871 | 90.0 % | 8.4 % | 5.5 % |
| **Jerárquico (sistema final)** | **EfficientNet-B0** | **0.869** | **89.8 %** | **9.1 %** | **5.9 %** |

- **El gran salto lo dio el transfer learning**: pasar de la CNN desde cero a ResNet-50 aportó 43.9 puntos de F1 macro.
- **Los pesos de clase hicieron daño** sobre la red preentrenada: bajaron el F1 macro 2.4 puntos y casi triplicaron las falsas alarmas.
- **La jerarquía empata con el modelo plano sin pesos** (0.871 frente a 0.877, dentro de la variación de ±1.3 puntos entre corridas). Su valor no está en el puntaje, sino en el control: permite elegir con un umbral cuántas malezas se aceptan perder frente a cuánta vegetación nativa se rocía, y saber de qué etapa viene cada error (tres de cada cuatro vienen de la etapa 1).
- **Tiempo de inferencia**: el sistema final procesa cada imagen en 17.1 ms, muy por debajo del límite de 100 ms del robot.
- **Frente a la literatura**: con la misma red y la misma partición que Olsen et al. (95.7 %), el ResNet-50 plano llega a 90.8 %, entrenando unas 13 épocas frente a cerca de 100.

## Cuadernos

Cada cuaderno se puede abrir directamente en Colab:

| Cuaderno | Contenido | Colab |
|---|---|---|
| `01 - exploración_de_datos` | Auditoría de las imágenes, desbalance plano frente a jerárquico, particiones oficiales, riesgo de fuga por ráfagas de captura y atajos de brillo | [Abrir](https://colab.research.google.com/github/GuillermoUribe03/deepweeds-cnn-clasificacion-malezas/blob/main/01%20-%20exploraci%C3%B3n_de_datos.ipynb) |
| `02 - preprocesado` | Vistas jerárquicas de una misma partición, normalización, aumento de datos y pipeline `tf.data` | [Abrir](https://colab.research.google.com/github/GuillermoUribe03/deepweeds-cnn-clasificacion-malezas/blob/main/02%20-%20preprocesado.ipynb) |
| `03 - línea_base_CNN_desde_cero` | CNN plana de nueve clases entrenada desde cero con pesos de clase | [Abrir](https://colab.research.google.com/github/GuillermoUribe03/deepweeds-cnn-clasificacion-malezas/blob/main/03%20-%20l%C3%ADnea_base_CNN_desde_cero.ipynb) |
| `04 - clasificación_jerárquica_con_transfer_learning` | Sistema de dos etapas, tres backbones, umbral de la etapa 1, evaluación *oracle* y *end-to-end*, latencia y origen de los errores | [Abrir](https://colab.research.google.com/github/GuillermoUribe03/deepweeds-cnn-clasificacion-malezas/blob/main/04%20-%20clasificaci%C3%B3n_jer%C3%A1rquica_con_transfer_learning.ipynb) |
| `05 - comparación_plano_y_jerárquico` | Ablación con ResNet-50 plano, con y sin pesos de clase | [Abrir](https://colab.research.google.com/github/GuillermoUribe03/deepweeds-cnn-clasificacion-malezas/blob/main/05%20-%20comparaci%C3%B3n_plano_y_jer%C3%A1rquico.ipynb) |

## Estructura del repositorio

```
├── 01 - exploración_de_datos.ipynb
├── 02 - preprocesado.ipynb
├── 03 - línea_base_CNN_desde_cero.ipynb
├── 04 - clasificación_jerárquica_con_transfer_learning.ipynb
├── 05 - comparación_plano_y_jerárquico.ipynb
├── INFORME_PROYECTO.PDF
├── ENTREGA1.PDF
├── LICENSE
└── README.md
```

## Cómo ejecutar los cuadernos

1. Abrir el cuaderno en Colab con el enlace de la tabla y activar la GPU: `Entorno de ejecución → Cambiar tipo de entorno → GPU (T4)`.
2. Ejecutar todas las celdas de arriba a abajo. No hace falta subir ningún archivo: cada cuaderno descarga el dataset desde Kaggle con `kagglehub`. Si Kaggle pide autenticación, basta con crear en Colab los secretos `KAGGLE_USERNAME` y `KAGGLE_KEY`.
3. Los cuadernos no dependen de archivos de otros cuadernos. Cada cuaderno de modelado reconstruye el pipeline del cuaderno 02 y verifica dos firmas antes de entrenar, una sobre las imágenes de entrenamiento y otra sobre el código del pipeline; si alguna no coincide, se detiene. Todos fijan la semilla 42.

Vale aclarar los tiempos de ejecución, pues el entrenamiento es pesado para Colab gratuito:

| Cuaderno | Entorno de los resultados guardados | Tiempo aproximado |
|---|---|---|
| 01 y 02 | Colab | Sin entrenamiento de modelos |
| 03 | Colab, GPU T4 | 71 min |
| 04 | Local, GPU RTX 3060 | 30 min en local; en Colab gratuito agota la cuota tras unas 2 horas, con 4 de sus 6 modelos entrenados |
| 05 | Colab, GPU T4 | 82 min |

El cuaderno 04 tiene el mismo código en ambos entornos; las firmas coincidieron y, hasta donde alcanzó a correr en Colab, las exactitudes de validación quedaron a menos de 1.5 puntos de las locales. Para ejecutarlo completo en Colab gratuito se recomienda dejar un solo backbone en `BACKBONES_A_ENTRENAR` (sección 1); el resto del cuaderno se adapta solo.

## Limitaciones

- Todo se evaluó en una sola partición, mientras que la literatura promedia cinco, y cada sistema viene de una sola corrida (la repetición del entrenamiento mostró variaciones de hasta 1.3 puntos de F1 macro).
- Se usaron 13 épocas por modelo, muy por debajo de las cerca de 100 de Olsen et al.
- La ablación se hizo con un solo backbone y solo compara la jerarquía con los pesos de clase.
- El conjunto de prueba comparte lugares y sesiones de captura con el de entrenamiento, por lo que las cifras miden fotos nuevas de terrenos ya vistos, no de un terreno nuevo.
- La latencia se midió en una RTX 3060 y no en el hardware del robot.

En definitiva, un modelo para un robot de aspersión no se debería juzgar solo por su exactitud, pues cada error se traduce en herbicida sobre vegetación nativa o en una maleza que sigue creciendo. El análisis completo está en `INFORME_PROYECTO.PDF`.

## Dataset

**DeepWeeds**: 17509 imágenes RGB de 256×256 píxeles, con 8 especies de maleza y la clase Negative, tomadas en ocho lugares del norte de Australia para el robot de aspersión selectiva AutoWeed.

- Descarga: [Kaggle](https://www.kaggle.com/datasets/imsparsh/deepweeds). También está disponible en el [repositorio oficial de A. Olsen](https://github.com/AlexOlsen/DeepWeeds).
- Artículo de referencia: A. Olsen et al., "DeepWeeds: A multiclass weed species image dataset for deep learning," *Scientific Reports*, vol. 9, art. 2058, 2019.

## Autores

- Guillermo Mejía Uribe
- Daniel Duque Rivera
