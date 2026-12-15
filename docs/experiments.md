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