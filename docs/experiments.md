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