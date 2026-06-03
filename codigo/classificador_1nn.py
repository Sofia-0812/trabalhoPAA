def classificador_1nn(treino_classes, treino_series, teste_classes, teste_series, metrica='dtw', r=None):
    #inicialmente definimos a métrica como dtw
    """
    Classificador 1-NN 
    obs: é importante depois criar uma função antes chamada normalização (ou algo do tipo) para normalizar as séries  - z normalização
    """
    acertos = 0 #aqui temos um contador global que fará a contagem dos acertos 
    total_teste = len(teste_classes) #aqui faço a contagem das linhas da base de dados teste
    
    # loop por cada série do arquivo de TESTE
    for i in range(total_teste): #aqui vamos passar por cada linha da série 
        serie_teste = teste_series[i] #Isola a série temporal de teste atual que queremos classificar nesta rodada do loop
        classe_real = teste_classes[i] # Guarda em uma variável qual é a classe verdadeira (o "gabarito") daquela série de teste atual. Guardamos isso para checar depois se o algoritmo acertou o palpite.
        
        menor_distancia = float('inf')
        classe_predita = None
        
        # varre comparando contra todas as séries de treini
        for j in range(len(treino_series)): #aqui, vamos percorrer todas aas linhas de treino
            serie_treino = treino_series[j] #pegamos as várias séries e vamos chamando as funções dtw ou ddtw
            classe_treino = treino_classes[j]
            
            if metrica == 'dtw':
                dist = dtw(serie_teste, serie_treino, r=r, apenas_dist=True)
            elif metrica == 'ddtw':
                dist = ddtw(serie_teste, serie_treino, r=r, apenas_dist=True)
            else:
                raise ValueError("Métrica inválida. Escolha 'dtw' ou 'ddtw'.")
                
            # atualiza se encontrou um vizinho mais próximo geométrico
            if dist < menor_distancia:
                menor_distancia = dist
                classe_predita = classe_treino
                
        # validação do acerto do classificador
        if classe_predita == classe_real:
            acertos += 1
    #retorna a acurácia: acuracia = acertos / total_teste
    return acertos / total_teste
