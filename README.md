# mfcc-bgl-prediction
(Carpeta análisis 2 de mis archivos), correspondiente a la implementación del método MFCC propuesto por Kermani, dentro del contexto del dataset MUST
Instrucciones:
1. El script generar_dataset_final.py genera el dataset que extrae las características MFCC
2. El script entrenar_modelo_final.py Implementa el model SVR implementado por kermani en el paper de referencia y realiza validación cruzada en cinco pliegues (esto podría generar data leakage, se comentará después en reunión)
3. El script entrenar_modelo_final_grouped2.py implementa el modelo SVR y realiza una validación más estricta conocida como validación por grupos.
4. El script de fine tuning es para encontrar los mejores parámetros del modelo SVR (no es necesario que lo ejecuten)

Deberán ejecutar cada script en el orden 1, 2, 3, observar los resultados, y estudiar cada código.  
