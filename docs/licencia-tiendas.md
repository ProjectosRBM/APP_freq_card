# Licencia y tiendas

El archivo `LICENSE` de este repositorio es GPLv3. **No se modificó.**

GPLv3 obliga a ofrecer el código fuente de la app a quien recibe el binario, y a que las obras derivadas sigan bajo GPL. Las condiciones de la App Store restringen la redistribución y han chocado, en otros proyectos, con la GPL. Play es menos rígida en ese punto, pero una app GPL igual tiene que cumplir la licencia (código disponible, avisos, sin términos adicionales que la contradigan).

Quien publique Pulso tiene que decidir, con asesoría si hace falta:

- mantener GPLv3 y distribuir de una forma compatible (por ejemplo código publicado y, en iOS, confirmar que las condiciones de Apple no se violan); o
- cambiar la licencia del proyecto a una que las tiendas acepten sin ese conflicto.

Eso es una decisión del titular del copyright. Un cambio de licencia no se hace en silencio ni solo en un README.

Además, el paquete de Bluetooth usado (`flutter_blue_plus` 1.36.8) es BSD-3, compatible con GPL. No se adoptó la serie 2.x: su licencia propia exige un pago para uso comercial y prohíbe relicenciar, lo que choca con GPLv3.

Los modelos se entrenaron con ECG5000 (UCR) y MIT-BIH (PhysioNet). Esas fuentes tienen sus propias condiciones de uso académico y de cita. No son un permiso para vender un dispositivo médico.
