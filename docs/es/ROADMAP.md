# Hoja de ruta

Implementado: interfaz inglés/español, fotos con cámara Android/iOS, importación, reconocimiento HTTP BoardSnap,
modo captura/foto y orientación explícitos, revisión editable, datos de partida,
validación de posición, copia de FEN completo o colocación y tablero de análisis
con movimientos legales, promociones, navegación y vuelta a la posición original,
además de evaluación local acotada, mejor jugada y variante principal con Stockfish.

Siguientes pasos:
1. Probar imágenes reales en Android, iOS y web contra el servidor configurado.
2. Publicar la configuración Docker/HTTPS preparada de BoardSnap: faltan servidor, DNS y URL real. Seguir [la guía](SERVER.md), revisar acceso/capacidad y probar con datos móviles.
3. Verificar Stockfish y su ciclo de vida en dispositivos Android/iOS físicos y navegadores objetivo.
4. Valorar historial persistente de escaneos y otras mejoras de exportación/uso por separado.
5. Revisar reconocimiento sin conexión y diagramas impresos como trabajo futuro.

El reconocimiento fotográfico sigue siendo experimental. La compatibilidad depende
del modelo del servidor y sus condiciones medidas; integrar Flutter no mejora su
precisión. No declarar estilos o plataformas compatibles sin probarlos. Las
correcciones permanecen locales salvo petición explícita del usuario.
