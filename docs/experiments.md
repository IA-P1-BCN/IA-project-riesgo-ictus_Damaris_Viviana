# Registro de experimentos

Todos los runs están en MLflow (experimento `stroke-classification`).
Salvo que se indique lo contrario, las métricas son de **validación**
(747 pacientes, ~37 positivos) con umbral 0.5. El test se reserva para
el modelo final (#13).

## Referencia: DummyClassifier (smoke-test)

| ROC-AUC | PR-AUC |
|---|---|
| 0.51 | 0.05 |

## Red neuronal densa (#7) — run `dense-nn-16-8`

**Configuración**
- Arquitectura: `16 → Dense(16, ReLU) → Dropout(0.3) → Dense(8, ReLU) → Dropout(0.3) → Dense(1, sigmoide)`, 417 parámetros
- Adam (lr 1e-3), `binary_crossentropy`, batch 64
- Desbalance: `class_weight` balanced ({0: 0.53, 1: 10.02})
- Preprocesado: `StandardScaler`, sin log
- Early stopping sobre `val_pr_auc` (paciencia 20, restaura los mejores pesos): paró en la época 35, mejor época 15

**Resultados en validación**

| Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0.784 | 0.114 | 0.199 | 0.815 | 0.189 |

**Lectura**
- Ordena los casos mucho mejor que el azar: PR-AUC ≈ 3,8 veces la tasa base del 5 %.
- Con umbral 0.5 detecta ~29 de 37 ictus, a costa de muchas falsas alarmas (precisión 0.11). El ajuste del umbral se hace en la #8.
- En las curvas de aprendizaje, la `val_loss` sigue bajando hasta la época 35 mientras la `val_pr_auc` empieza a caer desde la ~23: vigilar la loss habría elegido un modelo peor para detectar ictus.
- La PR-AUC se estanca pronto (~0.18): una red más grande o más épocas no parecen la vía de mejora.
- Entrenamiento reproducible: misma semilla, mismas métricas.

**Limitaciones**
- Con ~37 positivos, cada ictus mueve el recall 2,7 puntos.
- Val se ha usado para el early stopping, así que estas métricas son algo optimistas.

## Baseline: regresión logística (#6) — runs `logreg-none` y `logreg-balanced`

**Configuración**
- `LogisticRegression` (scikit-learn), `max_iter=1000`
- Preprocesado: `StandardScaler`, sin log (igual que la red)
- Dos variantes: sin compensar el desbalance y con `class_weight="balanced"`

**Resultados en validación**

| Variante | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| `logreg-none` | 0.000 | 0.000 | 0.000 | 0.824 | 0.169 |
| `logreg-balanced` | 0.730 | 0.127 | 0.216 | 0.821 | 0.163 |

**Lectura**
- Sin `class_weight` no predice ningún ictus con umbral 0.5, aunque ordena bien los casos (ROC-AUC 0.82): las probabilidades nunca llegan a 0.5. Confirma que hay que tratar el desbalance o ajustar el umbral (#8).
- Con `balanced` detecta ~27 de 37 ictus, con muchas falsas alarmas (precisión 0.13).
- Frente a la red (#7) los resultados son prácticamente equivalentes: la red tiene algo más de PR-AUC (0.189 frente a 0.163) y la regresión algo más de ROC-AUC. Con ~37 positivos, estas diferencias están dentro del ruido.
- La regresión logística no usa validación para entrenar, así que sus métricas no son optimistas (la red sí la usa para el early stopping).

## Desbalance de clases (#8) — runs `logreg-none`, `logreg-class-weight`, `logreg-smote`

**Configuración**
- Misma `LogisticRegression` y preprocesado que el baseline (#6)
- Tres estrategias: sin compensar, `class_weight="balanced"` y SMOTE (solo sobre train)
- Cada una con dos umbrales: 0.5 y el ajustado en val (`find_threshold_for_recall`):
  la mejor precisión entre los umbrales con recall ≥ 0.80 (`TARGET_RECALL`)

**Resultados en validación**

| Estrategia | Umbral | Recall | Precision | F1 | PR-AUC |
|---|---|---|---|---|---|
| none | 0.500 | 0.000 | 0.000 | 0.000 | 0.169 |
| none | 0.035 | 0.892 | 0.121 | 0.213 | 0.169 |
| class-weight | 0.500 | 0.730 | 0.127 | 0.216 | 0.163 |
| **class-weight** | **0.447** | **0.838** | **0.127** | **0.221** | **0.163** |
| SMOTE | 0.500 | 0.703 | 0.125 | 0.212 | 0.128 |
| SMOTE | 0.312 | 0.838 | 0.103 | 0.183 | 0.128 |

**Elección: `class_weight="balanced"` + umbral ajustado (0.447)**
- Prioriza el recall: detecta 31 de 37 ictus (≥ 80 %) con la mejor precisión y el mejor F1 de la tabla.
- SMOTE queda descartado: peor PR-AUC y peor precisión. Al interpolar pacientes genera valores imposibles en las columnas one-hot (p. ej. 0.4).
- Sin compensar, el umbral necesario es 0.035: las probabilidades están comprimidas cerca de 0 y el resultado es frágil ante pequeños cambios. Con `class_weight` el umbral está en una zona estable.
- Es la misma estrategia que usa la red (#7), lo que mantiene la comparación coherente.

**Limitaciones**
- Con ~37 positivos, cada ictus mueve el recall 2,7 puntos: las diferencias entre `none` y `class-weight` están dentro del ruido.
- El umbral se elige y se mide en val, así que estas métricas son optimistas. Se confirmará en test con el modelo final (#13).

## Control del overfitting (#9)

Runs con tag `issue = 9`: el grid (`experiment = overfitting-control`, semilla 42)
y la comprobación con semillas (`experiment = overfitting-seeds`).

**Cómo se mide**
- Gap = métrica en train − métrica en val. Train se evalúa con `model.predict()`
  (dropout apagado), no con el historial de Keras.
- Aviso de overfitting si el gap de ROC-AUC o PR-AUC supera 5 puntos (criterio
  del enunciado). Recall, precision y F1 dependen del umbral y solo se informan.
- La `loss` de train está ponderada por `class_weight` y la de val no: la
  distancia entre las dos curvas de pérdida no es todo sobreajuste.

**Grid de regularización** (val, umbral 0.5, semilla 42, ordenado por PR-AUC)

| Variante | PR-AUC | ROC-AUC | Recall | Gap PR-AUC | Gap ROC-AUC | Época evaluada |
|---|---|---|---|---|---|---|
| Dropout 0.5 | 0.216 | 0.818 | 0.784 | 0.002 | 0.035 | 31 |
| Dropout 0.3 + L2 (1e-3) | 0.189 | 0.824 | 0.811 | 0.037 | 0.029 | 22 |
| Solo early stopping | 0.189 | 0.819 | 0.784 | 0.051 ⚠️ | 0.042 | 16 |
| Dropout 0.3 (red #7) | 0.189 | 0.815 | 0.784 | 0.030 | 0.034 | 15 |
| Red pequeña (8), dropout 0.3 | 0.172 | 0.822 | 0.784 | 0.086 ⚠️ | 0.042 | 65 |
| Sin control (sin dropout ni early stopping) | 0.111 | 0.714 | 0.514 | 0.221 ⚠️ | 0.212 ⚠️ | 200 |

**Robustez con 3 semillas** (42, 1, 2; media ± desviación; el split no cambia)

| Variante | PR-AUC | ROC-AUC | Gap PR-AUC |
|---|---|---|---|
| Dropout 0.5 | 0.204 ± 0.011 | 0.816 ± 0.004 | 0.015 ± 0.012 |
| Dropout 0.3 (red #7) | 0.199 ± 0.010 | 0.819 ± 0.003 | 0.042 ± 0.043 |

**Antes y después**
| Sin control (200 épocas) | Dropout 0.5 + early stopping |
|---|---|
| ![Sin control](figures/learning_curves_no_control.png) | ![Dropout 0.5](figures/learning_curves_dropout05.png) |
- **Sin control**, la red memoriza train: PR-AUC 0.33 en train frente a 0.11 en
  val, y ROC-AUC 0.93 frente a 0.71 (gap de 21–22 puntos). En val solo detecta
  la mitad de los ictus (recall 0.51).
- **El early stopping es el control más efectivo**: por sí solo sube la PR-AUC en
  val de 0.111 a 0.189 y reduce el gap a ~5 puntos.
- **El dropout cierra el gap restante** sin perder rendimiento en val (gap de
  PR-AUC del 3 % con 0.3 y prácticamente nulo con 0.5).
- **La L2 no aporta una mejora clara** sobre el dropout 0.3.
- **Con regularización, el límite es la señal de los datos, no el sobreajuste**:
  la PR-AUC ronda 0.22 incluso en train. La mejora debe venir del preprocesado
  (#12), del umbral (#8) o de las features, no de regularizar más.

**Decisión**: dropout 0.5 con early stopping (nuevo valor por defecto de `NNConfig`).
Con 3 semillas, su PR-AUC en val empata con la de dropout 0.3 (diferencia de
0.005, menor que la desviación); gana por tener un gap menor y más estable. El
0.216 de la semilla 42 era en parte azar.

**Limitaciones**
- Val se ha usado para el early stopping y para elegir la configuración: sus
  métricas son algo optimistas. El gap definitivo es train − test, en la #13.
- Con ~37 positivos en val, la PR-AUC es ruidosa (la red pequeña muestra un gap
  de PR-AUC de 8,6 puntos con un gap de ROC-AUC normal; no se interpreta como
  efecto de la capacidad).
- 3 semillas dan una idea del ruido, no un intervalo de confianza.

## Comparativa final: baseline frente a red (#10) — runs `compare-logreg-balanced` y `compare-dense-nn`

**Configuración**
- Mismo split, mismo preprocesado (`StandardScaler`, sin log) ajustado solo con train
- Regresión logística con `class_weight="balanced"` (elegida en la #8)
- Red densa con dropout 0.5 y early stopping (elegida en la #9), semilla 42
- Cada modelo con dos umbrales: 0.5 y el ajustado en val para recall ≥ 0.80
- Script: `python -m src.compare_models`

**Resultados en validación**

| Modelo | Umbral | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Regresión logística (balanced) | 0.500 | 0.730 | 0.127 | 0.216 | 0.821 | 0.163 |
| **Regresión logística (balanced)** | **0.447** | **0.838** | **0.127** | **0.221** | **0.821** | **0.163** |
| Red densa (dropout 0.5) | 0.500 | 0.784 | 0.116 | 0.203 | 0.818 | 0.216 |
| Red densa (dropout 0.5) | 0.49997 | 0.811 | 0.120 | 0.209 | 0.818 | 0.216 |

**Conclusión: rendimiento prácticamente empatado; la regresión logística es ligeramente mejor en la práctica**
- Con el umbral ajustado, que es como se usaría el modelo, la logística detecta 31 de 37 ictus frente a 30 de la red, con algo más de precisión y mejor F1.
- La ROC-AUC es la misma (0.82): los dos modelos distinguen igual de bien pacientes con y sin ictus.
- La red solo gana en PR-AUC (0.216 frente a 0.163), que mide cómo ordena los casos, no cómo decide. Además, con 3 semillas baja a 0.204 ± 0.011, y su val se usó para el early stopping: es un valor optimista.
- A igualdad de rendimiento, la logística es preferible: más simple, interpretable (coeficientes por variable), más rápida de entrenar y sin usar val para entrenar.
- La elección del modelo final y su evaluación en test se hacen en la #13.

**Limitaciones**
- Con ~37 positivos en val, la diferencia de recall entre los dos modelos es de un solo ictus (2,7 puntos): está dentro del ruido.
- Los umbrales se eligen y se miden en val, así que todas las métricas ajustadas son optimistas.

## Búsqueda de hiperparámetros (#12) — runs `exp12-*`

**Configuración**
- Red de la #9 como referencia: capas 16-8, dropout 0.5, lr 1e-3, pesos `balanced`, early stopping
- Cada run cambia **una sola cosa** respecto a la referencia
- Mismo split y preprocesado que en #6–#10; semilla 42
- En todos los runs se registra el umbral 0.5 y el ajustado en val para recall ≥ 0.80 (`val_tuned_*`)
- Script: `python -m src.run_experiments --author <viviana|damaris>`
- Runs repartidos entre las dos (tag `author` en MLflow)

**Resultados en validación (umbral ajustado)**

| Run | Autora | Qué cambia | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| **referencia (#9)** | Viviana | — | **0.216** | 0.811 | 0.120 | 0.209 |
| pesos suaves | Viviana | peso de positivos a la mitad | 0.212 | 0.892 | 0.119 | 0.210 |
| lr 3e-4 | Viviana | learning rate | 0.198 | 0.838 | 0.115 | 0.202 |
| lr 3e-3 | Viviana | learning rate | 0.193 | 0.838 | 0.123 | 0.215 |
| dropout 0.3 | Damaris | dropout | 0.189 | 0.838 | 0.114 | 0.201 |
| red 32-16 | Damaris | arquitectura | 0.181 | 0.811 | 0.122 | 0.213 |
| red 8 | Damaris | arquitectura | 0.171 | 0.838 | 0.135 | 0.233 |
| sin pesos de clase | Viviana | pesos de clase | 0.157 | 0.811 | 0.129 | 0.222 |

Capturas de MLflow: [Viviana](figures/mlflow_runs_12_viviana.png) · [Damaris](figures/mlflow_runs_12_damaris.png)

**Conclusiones**
- **Ninguna variación mejora claramente a la referencia.** Tiene la mejor PR-AUC y
  las demás quedan a menos de 3 puntos, salvo las dos últimas.
- **Quitar los pesos de clase es lo que más empeora** (PR-AUC −6 puntos): con un 5 %
  de positivos, la red necesita que fallar un ictus penalice más. Confirma la #8.
- **Cambiar el learning rate, el dropout o la arquitectura no aporta**: la PR-AUC baja
  entre 2 y 4.5 puntos.
- **Los pesos suaves son prometedores**: misma PR-AUC que la referencia y detectan
  33 de 37 ictus (3 más) con la misma precisión. Con una sola semilla no basta
  para elegirlos.
- Con el umbral ajustado, todas las F1 están entre 0.20 y 0.23: la diferencia la
  marca la señal de los datos, no los hiperparámetros (igual que en la #9).

**Decisión**: se mantiene la configuración de la #9 para la red. La elección del
modelo final (red o regresión logística, #10) se hace en la #13.

**Limitaciones**
- Con ~37 positivos en val, un ictus son 2,7 puntos de recall; en la #9 la PR-AUC
  varió ±0.011 solo por cambiar la semilla. Diferencias menores de ~2 puntos son ruido.
- Una sola semilla por run.
- Los runs de cada autora se lanzaron en su ordenador; aun con la misma semilla,
  los resultados de Keras pueden variar un poco de una máquina a otra.
- El umbral se elige y se mide en val, así que las métricas ajustadas son optimistas.

## Modelo final (#13) — runs `logreg-class-weight` y `final-test`

**Elegido:** regresión logística `balanced` (run `logreg-class-weight`, #8), umbral
0.447 fijado en validación. Publicada con
`python -m src.export_model --run-id 7877d68c746d4ecb8885a085d2780ec4 --version logreg-balanced-v1`.

**Por qué:** en la #10 empata con la red y detecta un ictus más con el umbral de
trabajo; la #12 no encontró una configuración de red claramente mejor. A igualdad,
gana el modelo más simple e interpretable.

**Test (una sola vez, `python -m src.evaluate_final`):** recall 0.892, precision
0.147, F1 0.253, ROC-AUC 0.840, PR-AUC 0.173. Detecta 33 de 37 ictus con 191
falsas alarmas. Gap train − test: ROC-AUC 0.011, PR-AUC 0.035 (sin aviso de overfitting).

**Limitaciones:** con 37 positivos en test, el intervalo de error es amplio; el
umbral se eligió en una validación de 37 positivos; una sola partición de datos.

## Validación cruzada del baseline (#19) — run `cv-logreg-balanced`

**Configuración**
- Regresión logística `balanced` con el mismo preprocesado (`StandardScaler`, sin log)
- `StratifiedKFold` de 5 folds (barajado, semilla 42) sobre train + val: 4233 pacientes, 211 con ictus. El test no se usa
- Preprocesador y modelo en un `Pipeline`: el preprocesador se ajusta solo con la parte de entrenamiento de cada fold
- Umbral 0.5: el ajustado (0.447) se eligió en val, que ahora forma parte de los folds
- Script: `python -m src.cv_baseline`

**Resultados**

| Métrica | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Media ± desv. |
|---|---|---|---|---|---|---|
| Recall | 0.810 | 0.833 | 0.674 | 0.881 | 0.833 | 0.806 ± 0.070 |
| Precision | 0.138 | 0.141 | 0.128 | 0.143 | 0.135 | 0.137 ± 0.005 |
| F1 | 0.235 | 0.241 | 0.215 | 0.247 | 0.233 | 0.234 ± 0.011 |
| ROC-AUC | 0.829 | 0.833 | 0.813 | 0.858 | 0.840 | 0.835 ± 0.014 |
| PR-AUC | 0.195 | 0.182 | 0.208 | 0.191 | 0.193 | 0.194 ± 0.008 |

**Lectura**
- La ROC-AUC es estable (± 0.014): el 0.821 de val y el 0.840 de test (#13) caen dentro de ese rango.
- El recall es la métrica que más varía (de 0.674 a 0.881): con ~42 ictus por fold, cada caso mueve el recall unos 2,4 puntos. Una sola partición puede dar una impresión optimista o pesimista.
- La PR-AUC media (0.194) es más alta que la de val (0.163): la partición de val fue algo desfavorable para la logística. La ventaja de la red en PR-AUC (0.216, #10) es menor de lo que parecía, lo que refuerza el empate.
- Responde a la limitación de la #13 ("una sola partición de datos"): el rendimiento del baseline se mantiene en las 5 particiones.