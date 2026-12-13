# Arquitectura

Pulso es una app de bienestar. El teléfono lee lo que un sensor ya calcula (latidos por minuto y, a veces, intervalos RR) y avisa si eso se sale de lo que la persona configuró o de un modelo entrenado con datos públicos.

## Qué entra por Bluetooth

Servicio Heart Rate `0x180D`, característica Heart Rate Measurement `0x2A37`:

- bit 0: lpm en 8 o 16 bits
- bits 1 y 2: contacto del sensor (solo si el bit 2 dice que existe)
- bit 3: energía gastada, uint16 en kilojulios
- bit 4: uno o más intervalos RR, uint16 en unidades de 1/1024 s

Los campos de más de un byte van en little-endian. El lector de la app y el de `ml/common/hr_parser.py` se prueban contra los mismos bytes en `ml/tests/fixtures/hr_2a37_vectors.json`.

## Qué corre en el teléfono

1. **Reglas.** Límite alto y bajo de lpm, RMSSD de los últimos intervalos, pérdida de señal (8 s) y falta de contacto. Hace falta ver el mismo estado varias lecturas seguidas. Para apagar la alerta, el valor tiene que volver con un margen (histéresis) y sostenerse. No se repite el mismo aviso hasta que pasó el tiempo de calma (2 minutos) y la condición se volvió a cumplir.
2. **Modelo de ritmo.** Autoencoder denso. Si hay al menos 24 RR, usa `rhythm_rr`. Si no, y hay 30 muestras de lpm, usa `rhythm_bpm`. El puntaje es el error absoluto medio de la reconstrucción. En Android e iOS se intenta el archivo TFLite; si el intérprete no carga, se usan los mismos pesos en Dart. En otras plataformas (pruebas, web) se usa Dart.
3. **ECG opcional.** Solo si la persona importa un CSV. No interviene en el monitoreo en vivo.

El servicio en primer plano de Android (`connectedDevice`) se enciende al conectar un sensor real, para que el sistema no mate el proceso. El simulador no lo enciende: no hay un dispositivo Bluetooth asociado. En iOS el modo de fondo es `bluetooth-central`, con restauración de estado del central (`CBCentralManagerOptionRestoreIdentifierKey` vía `FlutterBluePlus.setOptions(restoreState: true)` antes de cualquier otro uso de BLE).

## Qué no entra

- SDK de partner de Samsung, Huawei, Garmin o Polar.
- Convertir ECG5000 en una serie de lpm. Esos latidos no tienen tiempo.
- Un diagnóstico con nombre (fibrilación, bloqueo, etc.). La interfaz habla de límites y de un patrón poco habitual.

## Dónde vive cada cosa

- `mobile/lib/domain/`: lector 0x2A37, HRV, reglas, red densa, segmentación de ECG, simulador.
- `mobile/lib/platform/`: BLE, notificaciones, servicio en primer plano, Health Connect / HealthKit, TFLite. En web se usan sustitutos vacíos para poder abrir la interfaz.
- `mobile/lib/state/monitor_controller.dart`: une la sesión, el modelo y el historial.
- `ml/`: entrenamiento reproducible y pruebas de Python.
