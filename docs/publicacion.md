# Publicación interna

Esto no deja la app lista para una tienda. Falta firma, cuentas y la decisión de licencia.

## Antes de cualquier tienda

- Leer [licencia-tiendas.md](licencia-tiendas.md). GPLv3 puede chocar con las condiciones de la App Store. No se cambió `LICENSE`.
- Escribir una política de privacidad (aunque los datos se queden en el teléfono, las tiendas la piden) y enlazarla desde el diálogo de Health Connect. Hoy el alias de permisos abre la actividad principal.
- Repetir el checklist de [pruebas.md](pruebas.md) en hardware real.
- No presentar Pulso como producto médico. En la ficha de la tienda debe decir que es bienestar, no diagnóstico, y no usar palabras como “detecta fibrilación” o “diagnóstico cardíaco”.

## Play (prueba interna)

1. Crear una clave de firma (`keytool`) y guardarla fuera del repositorio. El APK de depuración está firmado con la clave de debug; no sirve para Play.
2. `flutter build appbundle --release` con esa firma.
3. En Play Console: prueba interna, formulario de seguridad de datos (salud, Bluetooth, sin venta de datos, sin cuenta).
4. Declarar el permiso de Health Connect y la política de privacidad. Google revisa el uso de datos de salud.
5. `compileSdk` 37 y el tipo de servicio `connectedDevice` tienen que seguir declarados. No cambiar el nombre de la clase `com.pravera.flutter_foreground_task.service.ForegroundService`.

## TestFlight

1. Cuenta de Apple Developer, capability HealthKit en el identificador `com.projectosrbm.pulso`, perfil de aprovisionamiento.
2. Abrir el proyecto iOS en un Mac, archivar y subir. Este entorno no compiló iOS.
3. En App Store Connect, clasificación y texto de revisión: Bluetooth para un sensor de pulso estándar, HealthKit solo para leer frecuencia ya guardada, sin diagnóstico.
4. El modo de fondo `bluetooth-central` hay que justificarlo en la revisión: la sesión sigue mientras la banda está conectada.

## Qué queda de esta entrega

- Firma de release y subida a las consolas.
- Prueba con una banda real y, si se puede, con un iPhone.
- Decisión de licencia si se va a distribuir por la App Store o como producto de una empresa.
- El paquete `flutter_blue_plus` está fijado en 1.36.8 (BSD). La serie 2.x pide una licencia comercial para uso con fines de lucro y no es compatible con GPLv3; no se usó.
