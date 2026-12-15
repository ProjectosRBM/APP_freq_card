# Permisos

La app pide solo lo necesario para leer el pulso y avisar. No crea cuenta ni sube las lecturas.

## Android

| Permiso | Para qué |
| --- | --- |
| `BLUETOOTH_SCAN` (sin ubicación, Android 12+) | Buscar sensores `0x180D` |
| `BLUETOOTH_CONNECT` | Conectarse y suscribirse a `0x2A37` |
| `BLUETOOTH` + `ACCESS_FINE_LOCATION` (solo hasta API 30) | El escaneo antiguo exigía ubicación |
| `POST_NOTIFICATIONS` (Android 13+) | Mostrar alertas |
| `FOREGROUND_SERVICE` y `FOREGROUND_SERVICE_CONNECTED_DEVICE` | Mantener la sesión BLE con una notificación fija |
| `health.READ_HEART_RATE` | Leer el historial de Health Connect |

`minSdk` es 26. `compileSdk` es 37 porque la librería de Health Connect que usa el paquete `health` lo exige. La actividad principal extiende `FlutterFragmentActivity` para que el diálogo de Health Connect pueda abrirse.

Health Connect viene en el sistema desde Android 14. En Android 9–13 hace falta la app Health Connect de Play. La pantalla Salud explica que es historial, no un enlace en vivo.

## iOS

En `Info.plist`:

- `NSBluetoothAlwaysUsageDescription` y `NSBluetoothPeripheralUsageDescription`
- `UIBackgroundModes`: `bluetooth-central` y `fetch`
- `BGTaskSchedulerPermittedIdentifiers` del servicio en primer plano
- `NSHealthShareUsageDescription` y `NSHealthUpdateUsageDescription`

`Runner.entitlements` declara HealthKit. El identificador de restauración del central se activa en código antes de escanear. El despliegue mínimo del proyecto es iOS 15.

Falta, y no se puede hacer desde aquí: activar la capability HealthKit en el portal de Apple con una cuenta de desarrollador, y firmar la app.
