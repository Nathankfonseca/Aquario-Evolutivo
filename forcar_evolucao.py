import os
import sys
import argparse
import numpy as np
import torch

# Adicionar o diretório de trabalho ao system path para importar o aquario_evolutivo
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from aquario_evolutivo import Simulation, SPECIES_NAMES, DEFAULT_POP_SIZE

def run_forced_evolution(ticks=3000, reintroduce_n=15, mutation_rate=0.15, food_count=100, max_pop=None, keep_pct=20.0):
    print("=" * 60)
    print("INICIANDO SIMULAÇÃO DE EVOLUÇÃO FORÇADA (HEADLESS)")
    print(f"Configurações: Ticks={ticks}, n={reintroduce_n}, Mutação={mutation_rate}, Comida={food_count}")
    if max_pop is not None:
        print(f"Controle Populacional: Limite={max_pop}, Manter={keep_pct}% dos mais velhos")
    print("=" * 60)
    
    # Inicializar a simulação
    sim = Simulation()
    sim.food_count = food_count
    sim.mutation_rate = mutation_rate
    sim.save_on_extinction = True
    sim.auto_reintroduce = True
    sim.reintroduce_size = reintroduce_n
    
    if max_pop is not None:
        sim.population_control_enabled = True
        sim.max_pop_threshold = max_pop
        sim.keep_percentage = keep_pct
    
    # Reiniciar a população para aplicar as configurações
    sim.reset_population()
    
    # Rastreador de extinções
    extinctions = {sp: 0 for sp in range(sim.num_species)}
    
    # Loop de simulação
    for t in range(1, ticks + 1):
        # Mapeamento do estado das espécies antes do passo
        counts_before = [int(torch.sum(sim.species == sp).item()) for sp in range(sim.num_species)]
        
        # Executar um passo da simulação
        sim.step()
        
        # Verificar o estado após o passo para registrar estatísticas de extinção/reintrodução
        for sp in range(sim.num_species):
            count_after = int(torch.sum(sim.species == sp).item())
            # Detecta se a espécie passou por extinção e reintrodução (idade dos agentes zerada)
            if (counts_before[sp] > 0 and 
                count_after == reintroduce_n and 
                float(torch.sum(sim.age[sim.species == sp]).item()) == 0.0):
                extinctions[sp] += 1
                
        # Log de progresso a cada 500 ticks
        if t % 500 == 0 or t == 1:
            alive_str = ", ".join([f"{SPECIES_NAMES[sp]}: {int(torch.sum(sim.species == sp).item())} (Ext: {extinctions[sp]})" for sp in range(sim.num_species)])
            print(f"Tick {t:5d}/{ticks} | População ativa: [{alive_str}]")
            
        # Se todos os indivíduos de todas as espécies sumirem permanentemente
        if len(sim.positions) == 0:
            print(f"Aviso: Todos os agentes foram extintos no tick {t} e não puderam ser reintroduzidos.")
            break
            
    print("=" * 60)
    print("SIMULAÇÃO CONCLUÍDA")
    print(f"Ticks simulados: {sim.ticks}")
    print("Total de extinções por espécie:")
    for sp in range(sim.num_species):
        print(f"  - {SPECIES_NAMES[sp]}: {extinctions[sp]} extinções / reintroduções")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script para rodar evolução forçada headless no Aquário Evolutivo.")
    parser.add_argument("--ticks", type=int, default=3000, help="Quantidade de ticks a serem simulados.")
    parser.add_argument("--n", type=int, default=15, help="Quantidade de pontos a serem reintroduzidos por espécie extinta.")
    parser.add_argument("--mutation", type=float, default=0.15, help="Taxa de mutação neural para novos clones.")
    parser.add_argument("--food", type=int, default=100, help="Quantidade de comida no mapa.")
    parser.add_argument("--max_pop", type=int, default=None, help="Limite de população de uma espécie antes do controle de culling.")
    parser.add_argument("--keep_pct", type=float, default=20.0, help="Porcentagem de indivíduos mais velhos a manter no controle populacional.")
    
    args = parser.parse_args()
    run_forced_evolution(
        ticks=args.ticks, 
        reintroduce_n=args.n, 
        mutation_rate=args.mutation, 
        food_count=args.food,
        max_pop=args.max_pop,
        keep_pct=args.keep_pct
    )
