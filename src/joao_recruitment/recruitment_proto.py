"""
Protótipo do módulo de recrutamento de PLS (chuva de plântulas)
Versão para o esquema alométrico (run_caete_allom)

A injeção de C nos pools dos PLS recrutados (leaf, root, storage, sapwood e heartwood)
deve ser feita nos arrays inflado (com tamanho igual ao número de PLS), logo 
depois do loop de inflar e antes da chamada de model_allom.daily_budget_allom.

Todo o C injetado nos recrutas (C_in) é RETIRADO das PLS pré-existentes (as vivas
em vp_lsid antes do recrutamento), de forma que o C total da vegetação não muda
no evento de recrutamento (o recrutamento só redistribui C entre as PLS).

----------------------------------------------------------------------------
Fluxo diário dos eventos de recrutamento
----------------------------------------------------------------------------
O recrutamento deve ocorrer no dia 1 de cada mês (outra possibilidade é que isso ocorra no
último dia do mês).

Fluxo diário esperado em run_caete_allom:
    1. inflar            cleaf_allom[...] = vp_cleaf_allom ...   (já existe no código)
    2. recrutar          recruitment_step(pools, ...)            (o objetivo deste módulo)
                           2a. sortear recrutas
                           2b. calcular C_in e planejar a retirada (com verificação de CMIN)
                           2c. retirar C das pré-existentes
                           2d. injetar C nos recrutas
    3. Fortran           daily_budget_allom(...)
    4. novo vp_lsid      np.where(ocpavg > 0)[0]                 (já existe no código)
    5. desinflar         vp_cleaf_allom = dly_cleaf[vp_lsid] ... (já existe no código)
"""

import numpy as np

CMIN = 1.0e-6   # kgC/m2 - limiar de morte (global_par.cmin) -> aplicado para folhas E raízes

# Carbono inicial (kgC/m2) das PLS recrutadas: mesmos valores de init_caete_dyn.
# cwood NÃO entra aqui: é sempre csap + cheart.
SEEDLING_C = {       #definidos com base nos valores em init_caete_dyn
    "cleaf": 1.0,
    "croot": 0.8,
    "csto": 0.1,
    "csap": 0.1,     # só lenhosas (pls_table[6] > 0); gramíneas recebem 0
    "cheart": 0.0,   # em teoria, plântula não tem cerne
}

# No código final, devem ser as arrays inflados do tipo "cleaf_allom"
POOL_NAMES = ("cleaf", "croot", "csap", "cheart", "cwood", "csto") 

# Compartimentos dos quais o C é retirado das PLS pré-existentes (cwood fica de fora porque é csap + cheart)
DONOR_POOLS = ("cleaf", "croot", "csto", "csap", "cheart")

# Define se a retirada de C das PLS pré-existentes é direta ou inversamente proporcional ao seu coeficiente de ocupação
REMOVAL_MODES = ("ocp", "inv_ocp")


def should_recruit(date):
    """True se o evento de recrutamento deve ocorrer neste dia: o primeiro dia de cada mês.

    date : data completa (com ano, mês e dia) que deverá ser criada a partir de data numérica
    Posso criar a variável dates uma vez, antes do loop dos passos diários, em run_caete_allom:
    dates = cftime.num2date(day_indexes, self.time_unit, self.calendar) -> day_indexes já existe no código
    A partir disso, dates[step] é a data do passo atual e que vai entrar como argumento dessa função
    """
    
    return date.day == 1                    #dia 1 de qualquer mês, independentemente do tamanho do mês ou do calendário


def select_recruits(seedlingbank, vp_lsid, recruit_frac=1, rng=None):
    """Sorteia, entre as PLS MORTAS do banco de plântulas, quais serão recrutadas.

    seedlingbank     : banco de plântulas (PLS sobreviventes do main spin-up 2)
    vp_lsid          : índices das PLS vivas no passo de tempo t-1
    recruit_frac     : fração (0-1) selecionada das PLS recrutáveis 
    rng              : np.random.Generator (passe uma semente para reprodutibilidade) -> da mesma forma que no R

    Retorna array ordenado de índices REAIS das PLS a serem recrutadas (0..npls-1).
    """
    rng = np.random.default_rng() if rng is None else rng #o próprio python cria uma semente ou eu preciso definir uma
    dead_pls = np.setdiff1d(seedlingbank, vp_lsid)            #i.e., PLS no banco e fora de vp_lsid (i.e., as recrutáveis)
    n_recruit = int(round(recruit_frac * dead_pls.size))  #número de PLS a serem recrutadas
    if n_recruit < 1:
        return np.array([], dtype=int)                    #uma array vazia
    return np.sort(rng.choice(dead_pls, size=n_recruit, replace=False))


def seedling_carbon(recruits, pls_table, seedling_c=None):
    """C total (kgC/m2) que será injetado nos recrutas (C_in).

    recruits   : array retornado de select_recruits, com índices das PLS a serem recrutadas
    pls_table  : tabela de atributos das PLS, para verificação de PLS lenhosas
    seedling_c : dicionário com valores de C a serem injetados em cada pool da PLS

    Soma, para cada recruta, cleaf + croot + csto + (csap + cheart se lenhosa).
    Retorna a quantidade de C total que inject_seedlings vai adicionar aos pools
    e que plan_withdrawal vai retirar das PLS pré-existentes.
    """
    sc = SEEDLING_C if seedling_c is None else seedling_c
    if recruits.size == 0:
        return 0.0
    woody = pls_table[6, recruits] > 0.0  #construção de máscara booleana para PLS lenhosas                           
    #per_recruit é um array com o valor total de C de cada PLS
    per_recruit = (sc["cleaf"] + sc["croot"] + sc["csto"]
                   + np.where(woody, sc["csap"] + sc["cheart"], 0.0))
    return float(per_recruit.sum())


def withdrawal_weights(ocp, donors, removal_mode="ocp"):
    """
    Calcula o peso das PLS doadoras, ou seja, qual a fração do C injetado que cada PLS precisa perder
    Pesos normalizados (somam 1) de cada doadora na retirada de C.

    ocp          : array INFLADO (tamanho igual ao número de PLS) com os coeficientes de ocupação
                   do dia anterior (zeros nas PLS mortas)
    donors       : índices reais das PLS doadoras elegíveis
    removal_mode : "ocp"     -> peso_i = ocp_i       / soma(ocp_j)    -> remoção de C diretamente proporcional à ocupação 
                    (deve ser normalizado para incluir somente os coeficientes de ocupação das PLS elegíveis e que, portanto, de fato se tornam doadoras)
                   "inv_ocp" -> peso_i = (1 - ocp_i) / soma(1 - ocp_j)-> remoção de C inversamente proporcional à ocupação
    
    Retorna array com pesos normalizados das PLS doadoras
    """
    if removal_mode not in REMOVAL_MODES:
        raise ValueError(f"removal_mode deve ser um de {REMOVAL_MODES}, recebido: {removal_mode!r}")
    o = ocp[donors]                               #array com os coeficientes de ocupação das PLS doadoras
    raw = o if removal_mode == "ocp" else 1.0 - o #array com os próprios coeficientes de ocupação ou o seu inverso, dependendo do modo escolhido
    raw = np.clip(raw, 0.0, None)                 #proteção contra ocp levemente > 1 por arredondamento
    total = raw.sum()                             #resultado da soma dos coeficientes de ocupação das PLS doadoras
    if total <= 0.0:                              #caso especial que pode ocorrer se removal_mode é "inv_ocp", quando há só uma doadora
        return np.full(donors.size, 1.0 / donors.size)
    return raw / total                            #retorna array com coeficientes de ocupação já normalizados pela soma dos coeficientes dos PLS 
                                                  #que podem de fato ser doadores (pesos normalizados)


def plan_withdrawal(pools, donors, ocp, c_in, removal_mode="ocp", cmin=CMIN):
    """Calcula qual e quanto cada PLS pré-existente doa, sem alterar os pools (por isso é só um planejamento)

    Implementa a verificação de sobrevivência: doadoras cujas folhas e/ou raízes
    ficariam abaixo de cmin são excluídas e C_in é redistribuído entre as demais,
    repetindo até não haver violações.

    pools       : dicionário com os arrays inflados dos pools de C -> precisa ser criado no código do CAETE
    donors      : índices de todas as PLS pre-existentes (vp_lsid)
    ocp         : array INFLADO (tamanho npls) com a ocupação do dia anterior
                   (ocp[vp_lsid] = self.vp_ocp_allom; zeros nas mortas)
    c_in        : C total a ser retirado das PLS doadoras
    removal_mode: mode de retirada de C das PLS doadoras
    cmin        : quantidade mínima de C nas folhas e/ou raízes que determina a sobrevivência da PLS (limiar crítico)

    Retorna um dict com
        donors   : índices das PLS que efetivamente doam (i.e., doadoras elegíveis)
        frac     : fração f_i retirada de cada pool de cada doadora (alinhada a donors)
        removed  : C retirado de cada doadora, r_i (alinhado a donors)
        excluded : índices das PLS excluídas pela verificação de cmin
    ou None se não há doadora possível (evento deve ser cancelado).
    """
    eligible = np.asarray(donors, dtype=int).copy() #começa com todas as PLS pré-existentes (vp_lsid). O .copy() garante que, ao remover PLS de eligible, o vp_lsid original não seja afetado. 
    excluded = []
    if c_in <= 0.0:                                 #se não há C a retirar, a função devolve um plano vazio
        return dict(donors=np.array([], dtype=int), frac=np.array([]),
                    removed=np.array([]), excluded=np.array([], dtype=int))
    #o laço para testar quais PLS podem ser de fato doadoras -> executado até que existam PLS que possam doar
    while eligible.size > 0:  
        w = withdrawal_weights(ocp, eligible, removal_mode)
        r = c_in * w                                                   #array com C que cada doadora deve pagar durante a doação
        ctot = sum(pools[k][eligible] for k in DONOR_POOLS)            #array com C total (5 compartimentos - cleaf, croot, csto, csap, cheart) que cada doadora tem no passo de tempo atual
        with np.errstate(divide="ignore", invalid="ignore"):           #se uma PLS tiver ctot = 0, a divisão daria erro. np.inf marca essa PLS como incapaz de pagar, e ela é excluída
            f = np.where(ctot > 0.0, r / ctot, np.inf)                 #array com fração do C que cada PLS vai perder (carbono total que a PLS deve pagar/C total atual da PLS)

        leaf, root = pools["cleaf"][eligible], pools["croot"][eligible]#pega, nos arrays inflados, os valores de folha e raiz só das PLS elegíveis, na ordem de elegible
        #duas condições, avaliadas para cada PLS, com base na sua biomassa atual e com base na biomassa após a potencial retirada de C
        #& (do NumPy) garante que as duas condiçõescá sejam verificadas para retornar True (ou seja, o resultado é um array booleano)
        leaf_bad = (leaf >= cmin) & (leaf * (1.0 - f) < cmin)          #folha cruzaria o limiar de cmin
        root_bad = (root >= cmin) & (root * (1.0 - f) < cmin)          #raiz cruzaria o limiar de cmin
        #retorna array booleano, com base se uma OU (|) outra condição for atendida
        bad = (f >= 1.0) | leaf_bad | root_bad                         #f >= 1 -> doaria todo (ou mais que todo) o seu C
        #bad.any() é True se houver pelo menos um True no array. if not bad.any(), se nehuma PLS violou nada
        if not bad.any():
            return dict(donors=eligible, frac=f, removed=r,
                        excluded=np.array(sorted(excluded), dtype=int))#se o loop terminar na primeira iteração (i.e., todas as PLS são viáveis), em excluded haverá uma array vazia
        #se o loop chega aqui, algum PLS violou as condições
        excluded.extend(eligible[bad].tolist())                        #essas PLS não doam nada...
        #~ inverte a máscara booleana bad, então eligible fica só com as PLS que não violaram as condições
        eligible = eligible[~bad]                                      #elegible menor retorna ao topo do loop while
                                                                       #w, r, f são recalculados para as PLS que passaram nos testes, mas usando o mesmo valor de c_in (= redistribuição de C)
    #se todas as PLS forem excluidas, não há quem pague c_in e a função retorna None -> recruitment_step cancela o evento de recrutamento
    return None


def withdraw_carbon(pools, plan):
    """Aplica a retirada planejada de C nos arrays INFLADOS

    pools: dicionário com os arrays inflados dos pools de C -> precisa ser criado no código do CAETE
    plan : dicionário retornado de plan_withdrawal
    
    Cada um dos 5 pools da doadora i é multiplicado por (1 - f_i): a mesma
    proporção sai de todos os pools. cwood é recalculado como csap + cheart (não preciso tirar C diretamente de cwood).
    Retorna o proprio dicionario pools com as arrays infladas atualizadas para as PLS doadoras
    """
    d, f = plan["donors"], plan["frac"]
    #se não há doadores, os arrays inflados dos pools de C permanecem inalterados
    if d.size == 0:
        return pools
    #retirada de C de cada pool para todas as PLS doadoras (com exceção de cwood)
    for k in DONOR_POOLS:
        pools[k][d] *= (1.0 - f)
    #atualização de cwood
    pools["cwood"][d] = pools["csap"][d] + pools["cheart"][d]
    return pools


def inject_seedlings(pools, recruits, pls_table, seedling_c=None):
    """Injeta carbono de plântula nos arrays INFLADOS (tamanho igual ao número de PLS)

    pools      : dicionário com os arrays inflados dos pools de C -> precisa ser criado no código do CAETE
    recruits   : índices reais das PLS recrutadas (saída de select_recruits)
    pls_table  : tabela de atributos das PLS, para verificação de PLS lenhosas
    seedling_c : dict com o C inicial (padrão: SEEDLING_C) das recrutas -> mas eu posso passar outro dicionário com outros valores de C

    Os recrutas são PLS mortas, então suas posições estão em zero no array inflado
    Retorna o proprio dicionario pools com as arrays infladas atualizadas para as PLS que foram recrutadas
    """
    sc = SEEDLING_C if seedling_c is None else seedling_c
    assert sc["cleaf"] >= CMIN or sc["croot"] >= CMIN, "plântula abaixo de cmin morreria"  #verificando se os valores iniciais de C escolhidos para folhas e raízes são maiores do que a quantidade mínima para sobrevivência
                                                                                           #se estiverem abaixo, a execução é encerrada
    if recruits.size == 0:
        return pools

    # máscara de lenhosas (máscara booleana -> True/False), ALINHADA a `recruits` (tamanho = recruits.size). E não vp_lsid.size, como ocorre durante a repopulação do spin-up
    woody = pls_table[6, recruits] > 0.0

    pools["cleaf"][recruits] += sc["cleaf"]
    pools["croot"][recruits] += sc["croot"]
    pools["csto"][recruits] += sc["csto"]
    pools["csap"][recruits] += np.where(woody, sc["csap"], 0.0)                              #adiciona 0.1 para PLS lenhosas e 0.0 para não lenhosas
    pools["cheart"][recruits] += np.where(woody, sc["cheart"], 0.0)                          #adiciona 0 para PLS lenhosas e não-lenhosas ("plântulas" ainda não têm heaart wood -> como acontece em init_caete_dyn)
    # madeira total acima do solo = alburno + cerne (mesma regra de init_caete_dyn)
    pools["cwood"][recruits] = pools["csap"][recruits] + pools["cheart"][recruits]
    return pools


def recruitment_step(pools, vp_lsid, seedlingbank, pls_table, ocp, date,
                     recruit_frac=1, seedling_c=None, removal_mode="ocp", rng=None):
    """Chamar uma vez por dia, entre o inflar e a chamada ao Fortran.
    É a execução do processo de recrutamento propriamente dito

    Todos os argumentos dessa função já estão descritos nas funções anteriores
    
    Modifica os arrays de `pools` in-place quando há evento: primeiro retira C das
    PLS pré-existentes, depois injeta exatamente a mesma quantidade nos recrutas.

    Retorna (recruits, info), em que info é um dict com
        c_in      : C injetado nos recrutas (kgC/m2)
        c_out     : C retirado das pré-existentes (kgC/m2) -> igual a c_in
        donors    : PLS que doaram C
        excluded  : PLS excluídas da doação pela verificação de CMIN
        cancelled : True se o evento foi cancelado por falta de doadoras
    """
    recruits = np.array([], dtype=int)
    info = dict(c_in=0.0, c_out=0.0, donors=np.array([], dtype=int),
                excluded=np.array([], dtype=int), cancelled=False)

    if not should_recruit(date):                #não é dia 1 -> recruits volta como um array vazio e nada muda
        return recruits, info

    recruits = select_recruits(seedlingbank, vp_lsid, recruit_frac, rng)
    if recruits.size == 0:                      #se é dia 1 e o evento deveria acontecer, mas não há recrutas, nada muda
        return recruits, info

    # quanto C entra e de quais PLS pré-existentes ele sai
    c_in = seedling_carbon(recruits, pls_table, seedling_c)
    plan = plan_withdrawal(pools, vp_lsid, ocp, c_in, removal_mode)
    if plan is None:                            #nenhuma PLS pré-existente pode doar sem morrer -> cancela o evento
        info.update(c_in=0.0, cancelled=True)
        return np.array([], dtype=int), info

    # retirada de C das PLS pré-existentes seguida da injeção de C para os recrutas
    withdraw_carbon(pools, plan)
    inject_seedlings(pools, recruits, pls_table, seedling_c)

    info.update(c_in=c_in, c_out=float(plan["removed"].sum()),
                donors=plan["donors"], excluded=plan["excluded"])
    return recruits, info