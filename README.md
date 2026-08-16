# Aquário Evolutivo

Este projeto implementa uma simulação de ecossistema baseada em redes neurais, utilizando PyTorch para o processamento e Tkinter para a interface gráfica. O sistema simula um ambiente de sobrevivência e evolução onde diferentes espécies competem por recursos, reproduzem-se e interagem através de uma cadeia alimentar.

## Funcionalidades

- **Simulação Baseada em Redes Neurais:** Cada agente na simulação é controlado por uma rede neural (PyTorch) que toma decisões de movimento com base na detecção de alimentos, inimigos, aliados e no seu nível atual de energia.
- **Aceleração via GPU (CUDA):** Suporte opcional a aceleração por hardware utilizando CUDA. Em caso de indisponibilidade, o sistema utiliza a CPU otimizada (monothread) para garantir a estabilidade da interface gráfica.
- **Cadeia Alimentar e Predação:** O ambiente inclui uma matriz de predação definida, permitindo relações complexas de presa e predador entre as diferentes espécies.
- **Dinâmica Populacional e Mutação:** Agentes que acumulam energia suficiente podem se reproduzir (clonagem com mutação). A taxa de mutação e os custos metabólicos são ajustáveis.
- **Interface Gráfica Interativa (GUI):** Interface construída em Tkinter que permite a visualização em tempo real da simulação, gráficos estatísticos do histórico populacional e controles dinâmicos.
- **Execução Headless:** Suporte a simulação sem interface gráfica (`forcar_evolucao.py`), ideal para rodar múltiplas gerações e forçar o treinamento evolutivo das redes neurais de forma rápida.
- **Controle Populacional e Extinção:** Mecanismos de controle para gerenciar superpopulações (culling) e opções de reintrodução automática de espécies em caso de extinção.

## Organização do Projeto

- **`aquario_evolutivo.py`**: Arquivo principal contendo a lógica central da simulação e a interface gráfica baseada em Tkinter. Gerencia o ciclo principal de atualização, renderização e processamento dos tensores PyTorch.
- **`forcar_evolucao.py`**: Script para execução em modo headless (sem interface gráfica). Utilizado para simular milhares de iterações de evolução acelerada via linha de comando, útil para treinamento contínuo das espécies.
- **`test_aquario.py`**: Conjunto de testes para validar a integridade da simulação. Cobre desde a criação de instâncias até ciclos de vida, processamento neural, movimentação e interações predatórias.
- **`Pesos/`**: Diretório utilizado para armazenar e carregar os pesos das redes neurais, permitindo salvar o progresso evolutivo das espécies e restaurá-lo em novas execuções.
- **`Cadeia alimentar - presa predador/`**: (Opcional/Documentação) Materiais complementares ou configurações experimentais detalhando a hierarquia da teia alimentar do ecossistema.

## Requisitos

Para executar a simulação localmente, certifique-se de possuir o Python instalado em conjunto com as bibliotecas essenciais:
- `torch` (PyTorch) - Recomenda-se a instalação com suporte CUDA para melhor performance.
- `numpy`
- `scipy`
- `tkinter` (padrão em instalações Python no Windows/macOS)
