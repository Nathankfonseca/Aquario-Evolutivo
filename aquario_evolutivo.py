import sys
import time
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from scipy.spatial import cKDTree
import torch

# GPU Device Selection & Logging
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 60)
print(f"BACKEND NEURAL: PyTorch utilizando dispositivo: {DEVICE.type.upper()}")
if DEVICE.type == "cpu":
    # Limit PyTorch to 1 CPU thread to prevent thread overhead and CPU starvation of the Tkinter GUI thread
    torch.set_num_threads(1)
    print("AVISO: CUDA não está disponível no PyTorch ativo. As redes rodarão na CPU (Otimizado: Monothread para estabilidade da GUI).")
    print("Para habilitar aceleração total por GPU NVIDIA, instale PyTorch com suporte CUDA:")
    print("  conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia")
else:
    # Limit fallback threads even if CUDA is available
    torch.set_num_threads(1)
print("=" * 60)

# Simulation configuration defaults
MAP_SIZE = 800
DEFAULT_POP_SIZE = 25  # per species
NUM_SPECIES = 4

SPECIES_COLORS = [
    "#ff5555",  # Coral Red (Species 0)
    "#8be9fd",  # Neon Blue (Species 1)
    "#ffb86c",  # Pastel Orange (Species 2)
    "#bd93f9",  # Electric Violet (Species 3)
    "#50fa7b",  # Emerald Green (Species 4)
    "#ff79c6",  # Hot Pink (Species 5)
]

SPECIES_NAMES = ["Ignis", "Aqua", "Terra", "Aether", "Flora", "Chaos"]

class Simulation:
    def __init__(self, map_size=MAP_SIZE, num_species=NUM_SPECIES):
        self.map_size = map_size
        self.num_species = num_species
        
        # Hyperparameters (can be changed dynamically)
        self.food_energy = 15.0
        self._kill_reward = 80.0
        self.n_detect = 3  # number of allies to detect
        self.attack_radius = 15.0
        self.mutation_rate = 0.1
        self.base_metabolic_cost = 0.05
        self.food_count = 120
        self.max_energy = 200.0
        self.reproduce_threshold = 180.0
        self.reproduce_cost = 20.0
        self.default_pop_size = DEFAULT_POP_SIZE
        self.food_collision_radius = 6.0
        self.combat_enabled = True
        
        # Extinction and Reintroduction options
        self.save_on_extinction = False
        self.auto_reintroduce = False
        self.reintroduce_size = DEFAULT_POP_SIZE
        
        # Population control options
        self.population_control_enabled = False
        self.max_pop_threshold = 100
        self.keep_percentage = 20.0
        
        # Dieta e Cadeia Alimentar (Food Web)
        self.can_eat_map_food = [True] * 6
        self.predation_matrix = np.ones((6, 6), dtype=bool)
        np.fill_diagonal(self.predation_matrix, False)
        self.kill_reward_matrix = np.full((6, 6), self.kill_reward, dtype=np.float32)
        
        # Neural configurations per species
        self.enabled_inputs = {}
        self.hidden_layers_config = {}
        self.next_enabled_inputs = {}
        self.next_hidden_layers_config = {}
        for sp in range(6):
            self.enabled_inputs[sp] = ["allies", "enemy", "food", "energy"]
            self.hidden_layers_config[sp] = [8]
            self.next_enabled_inputs[sp] = ["allies", "enemy", "food", "energy"]
            self.next_hidden_layers_config[sp] = [8]
            
        # Neural weights lists per species
        self.weights = {}
        self.biases = {}
        
        # Initialize state arrays (Structure of Arrays - SoA)
        self.positions = torch.empty((0, 2), device=DEVICE, dtype=torch.float32)
        self.velocities = torch.empty((0, 2), device=DEVICE, dtype=torch.float32)
        self.headings = torch.empty(0, device=DEVICE, dtype=torch.float32)
        self.species = torch.empty(0, device=DEVICE, dtype=torch.int32)
        self.energy = torch.empty(0, device=DEVICE, dtype=torch.float32)
        self.age = torch.empty(0, device=DEVICE, dtype=torch.float32)
        self.memory = torch.empty((0, 2), device=DEVICE, dtype=torch.float32)
        
        # Food positions
        self.food_positions = torch.rand(self.food_count, 2, device=DEVICE) * (self.map_size - 50) + 25
        
        # Statistics history
        self.history = {
            "ticks": [],
            "populations": [[] for _ in range(self.num_species)]
        }
        self.ticks = 0
        self.combat_events = []  # Store combat coordinates to show visual indicators

        self.reset_population()

    def reset_population(self, pop_size=None, preserve_weights=None):
        if pop_size is not None:
            self.default_pop_size = pop_size
        else:
            pop_size = getattr(self, "default_pop_size", DEFAULT_POP_SIZE)
            
        # Copy next_ configs to active configs
        for sp in range(6):
            if sp in self.next_enabled_inputs:
                self.enabled_inputs[sp] = list(self.next_enabled_inputs[sp])
            if sp in self.next_hidden_layers_config:
                self.hidden_layers_config[sp] = list(self.next_hidden_layers_config[sp])
            
        self.ticks = 0
        self.history = {
            "ticks": [],
            "populations": [[] for _ in range(self.num_species)]
        }
        self.combat_events = []
        
        # Start with pop_size agents for each species
        total_initial = pop_size * self.num_species
        
        self.positions = torch.rand(total_initial, 2, device=DEVICE) * (self.map_size - 200) + 100
        self.velocities = torch.zeros((total_initial, 2), device=DEVICE, dtype=torch.float32)
        self.headings = torch.rand(total_initial, device=DEVICE) * (2 * np.pi)
        
        # Distribute species evenly
        species_list = []
        for sp in range(self.num_species):
            species_list.extend([sp] * pop_size)
        self.species = torch.tensor(species_list, dtype=torch.int32, device=DEVICE)
        
        self.energy = torch.full((total_initial,), 100.0, dtype=torch.float32, device=DEVICE)
        self.age = torch.zeros(total_initial, dtype=torch.float32, device=DEVICE)
        self.memory = torch.zeros((total_initial, 2), dtype=torch.float32, device=DEVICE)
        
        # Neural weights lists initialized for each active species
        old_weights = dict(getattr(self, "weights", {}))
        old_biases = dict(getattr(self, "biases", {}))
        
        self.weights = {}
        self.biases = {}
        for sp in range(self.num_species):
            sp_str = str(sp)
            if preserve_weights is not None and isinstance(preserve_weights, dict) and (sp_str in preserve_weights or sp in preserve_weights):
                sp_data = preserve_weights.get(sp_str, preserve_weights.get(sp))
                if sp_data and len(sp_data) > 0:
                    self.weights[sp] = []
                    self.biases[sp] = []
                    for layer in sp_data:
                        w_np = np.array(layer["w"], dtype=np.float32)
                        b_np = np.array(layer["b"], dtype=np.float32)
                        if w_np.ndim == 2:
                            w_np = np.expand_dims(w_np, axis=0)
                            b_np = np.expand_dims(b_np, axis=0)
                        w_tensor = torch.from_numpy(w_np).float().to(DEVICE).repeat(pop_size, 1, 1)
                        b_tensor = torch.from_numpy(b_np).float().to(DEVICE).repeat(pop_size, 1, 1)
                        self.weights[sp].append(w_tensor)
                        self.biases[sp].append(b_tensor)
                    continue

            if preserve_weights is True and sp in old_weights and len(old_weights[sp]) > 0 and old_weights[sp][0].shape[0] > 0:
                expected_layers = self.get_layer_sizes(sp)
                matches = True
                if len(old_weights[sp]) == len(expected_layers) - 1:
                    for l_i in range(len(old_weights[sp])):
                        if old_weights[sp][l_i].shape[1] != expected_layers[l_i] or old_weights[sp][l_i].shape[2] != expected_layers[l_i+1]:
                            matches = False
                            break
                else:
                    matches = False

                if matches:
                    self.weights[sp] = []
                    self.biases[sp] = []
                    for l_i in range(len(old_weights[sp])):
                        best_w = old_weights[sp][l_i][0:1].repeat(pop_size, 1, 1)
                        best_b = old_biases[sp][l_i][0:1].repeat(pop_size, 1, 1)
                        self.weights[sp].append(best_w)
                        self.biases[sp].append(best_b)
                    continue

            self.init_species_weights(sp, pop_size)
        
        # Reset food
        self.food_positions = torch.rand(self.food_count, 2, device=DEVICE) * (self.map_size - 50) + 25

    def export_scenario_dict(self):
        """Export full scenario configuration including parameters, food web, architectures, and species models/weights."""
        scenario = {
            "version": 1,
            "hyperparameters": {
                "map_size": int(self.map_size),
                "num_species": int(self.num_species),
                "default_pop_size": int(getattr(self, "default_pop_size", DEFAULT_POP_SIZE)),
                "food_count": int(self.food_count),
                "food_energy": float(self.food_energy),
                "kill_reward": float(self.kill_reward),
                "attack_radius": float(self.attack_radius),
                "mutation_rate": float(self.mutation_rate),
                "n_detect": int(self.n_detect),
                "base_metabolic_cost": float(self.base_metabolic_cost),
                "reproduce_threshold": float(self.reproduce_threshold),
                "reproduce_cost": float(self.reproduce_cost),
                "combat_enabled": bool(self.combat_enabled),
                "save_on_extinction": bool(self.save_on_extinction),
                "auto_reintroduce": bool(self.auto_reintroduce),
                "reintroduce_size": int(self.reintroduce_size),
                "population_control_enabled": bool(self.population_control_enabled),
                "max_pop_threshold": int(self.max_pop_threshold),
                "keep_percentage": float(self.keep_percentage),
            },
            "food_web": {
                "can_eat_map_food": [bool(x) for x in self.can_eat_map_food],
                "predation_matrix": self.predation_matrix.tolist(),
                "kill_reward_matrix": self.kill_reward_matrix.tolist(),
            },
            "architectures": {
                "enabled_inputs": {str(sp): list(self.enabled_inputs.get(sp, [])) for sp in range(6)},
                "hidden_layers_config": {str(sp): list(self.hidden_layers_config.get(sp, [])) for sp in range(6)},
                "next_enabled_inputs": {str(sp): list(self.next_enabled_inputs.get(sp, [])) for sp in range(6)},
                "next_hidden_layers_config": {str(sp): list(self.next_hidden_layers_config.get(sp, [])) for sp in range(6)},
            },
            "weights": {}
        }
        
        for sp in range(6):
            if sp in self.weights and len(self.weights[sp]) > 0 and self.weights[sp][0].shape[0] > 0:
                idx_S = torch.where(self.species == sp)[0]
                if len(idx_S) > 0:
                    best_local_idx = torch.argmax(self.age[idx_S]).item()
                else:
                    best_local_idx = 0
                
                sp_weights = []
                for i in range(len(self.weights[sp])):
                    w_np = self.weights[sp][i][best_local_idx].cpu().numpy().tolist()
                    b_np = self.biases[sp][i][best_local_idx].cpu().numpy().tolist()
                    sp_weights.append({"w": w_np, "b": b_np})
                scenario["weights"][str(sp)] = sp_weights
                
        return scenario

    def import_scenario_dict(self, scenario_dict, apply_weights=True):
        """Import full scenario configuration dict into the simulation."""
        if not isinstance(scenario_dict, dict):
            return False, "Dados do cenário inválidos."
            
        hp = scenario_dict.get("hyperparameters", {})
        if "map_size" in hp: self.map_size = int(hp["map_size"])
        if "num_species" in hp: self.num_species = int(hp["num_species"])
        if "default_pop_size" in hp: self.default_pop_size = int(hp["default_pop_size"])
        if "food_count" in hp: self.food_count = int(hp["food_count"])
        if "food_energy" in hp: self.food_energy = float(hp["food_energy"])
        if "kill_reward" in hp: self._kill_reward = float(hp["kill_reward"])
        if "attack_radius" in hp: self.attack_radius = float(hp["attack_radius"])
        if "mutation_rate" in hp: self.mutation_rate = float(hp["mutation_rate"])
        if "n_detect" in hp: self.n_detect = int(hp["n_detect"])
        if "base_metabolic_cost" in hp: self.base_metabolic_cost = float(hp["base_metabolic_cost"])
        if "reproduce_threshold" in hp: self.reproduce_threshold = float(hp["reproduce_threshold"])
        if "reproduce_cost" in hp: self.reproduce_cost = float(hp["reproduce_cost"])
        if "combat_enabled" in hp: self.combat_enabled = bool(hp["combat_enabled"])
        if "save_on_extinction" in hp: self.save_on_extinction = bool(hp["save_on_extinction"])
        if "auto_reintroduce" in hp: self.auto_reintroduce = bool(hp["auto_reintroduce"])
        if "reintroduce_size" in hp: self.reintroduce_size = int(hp["reintroduce_size"])
        if "population_control_enabled" in hp: self.population_control_enabled = bool(hp["population_control_enabled"])
        if "max_pop_threshold" in hp: self.max_pop_threshold = int(hp["max_pop_threshold"])
        if "keep_percentage" in hp: self.keep_percentage = float(hp["keep_percentage"])
        
        fw = scenario_dict.get("food_web", {})
        if "can_eat_map_food" in fw:
            self.can_eat_map_food = [bool(x) for x in fw["can_eat_map_food"]]
        if "predation_matrix" in fw:
            self.predation_matrix = np.array(fw["predation_matrix"], dtype=bool)
        if "kill_reward_matrix" in fw:
            self.kill_reward_matrix = np.array(fw["kill_reward_matrix"], dtype=np.float32)
            
        arch = scenario_dict.get("architectures", {})
        if "enabled_inputs" in arch:
            for k, v in arch["enabled_inputs"].items():
                sp_k = int(k)
                self.enabled_inputs[sp_k] = [str(x) for x in v]
                self.next_enabled_inputs[sp_k] = [str(x) for x in v]
        if "hidden_layers_config" in arch:
            for k, v in arch["hidden_layers_config"].items():
                sp_k = int(k)
                self.hidden_layers_config[sp_k] = [int(x) for x in v]
                self.next_hidden_layers_config[sp_k] = [int(x) for x in v]
        if "next_enabled_inputs" in arch:
            for k, v in arch["next_enabled_inputs"].items():
                self.next_enabled_inputs[int(k)] = [str(x) for x in v]
        if "next_hidden_layers_config" in arch:
            for k, v in arch["next_hidden_layers_config"].items():
                self.next_hidden_layers_config[int(k)] = [int(x) for x in v]
                
        loaded_weights = scenario_dict.get("weights", {})
        
        self.reset_population(preserve_weights=(loaded_weights if apply_weights else None))
        return True, "Cenário importado com sucesso!"

    def save_scenario(self, filepath):
        """Save full scenario configuration to a JSON file."""
        try:
            import json
            import os
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            sc_dict = self.export_scenario_dict()
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(sc_dict, f, indent=4)
            return True, f"Cenário salvo com sucesso em '{filepath}'!"
        except Exception as e:
            return False, f"Erro ao salvar cenário: {str(e)}"

    def load_scenario(self, filepath):
        """Load full scenario configuration from a JSON file."""
        try:
            import json
            with open(filepath, 'r', encoding='utf-8') as f:
                sc_dict = json.load(f)
            return self.import_scenario_dict(sc_dict, apply_weights=True)
        except Exception as e:
            return False, f"Erro ao carregar cenário: {str(e)}"


    @property
    def kill_reward(self):
        return getattr(self, "_kill_reward", 80.0)
        
    @kill_reward.setter
    def kill_reward(self, val):
        self._kill_reward = float(val)
        if hasattr(self, "kill_reward_matrix"):
            self.kill_reward_matrix.fill(float(val))

    def update_food_count(self):
        current_count = len(self.food_positions)
        if current_count < self.food_count:
            # Spawn more food
            extra = self.food_count - current_count
            new_food = torch.rand(extra, 2, device=DEVICE) * (self.map_size - 50) + 25
            self.food_positions = torch.cat([self.food_positions, new_food], dim=0)
        elif current_count > self.food_count:
            # Shrink food array
            self.food_positions = self.food_positions[:self.food_count]

    def get_input_size(self, sp):
        size = 0
        inputs = self.enabled_inputs[sp]
        if "allies" in inputs:
            size += 2 * self.n_detect
        if "enemy" in inputs:
            size += 2
        if "food" in inputs:
            size += 2
        if "energy" in inputs:
            size += 1
        if "borders" in inputs:
            size += 4
        if "velocity" in inputs:
            size += 4
        if "memory" in inputs:
            size += 2
        if "prey" in inputs:
            size += 2
        if "predator" in inputs:
            size += 2
        return size
        
    def get_output_size(self, sp):
        size = 2  # rotation, thrust
        if "memory" in self.enabled_inputs[sp]:
            size += 2
        return size
        
    def get_layer_sizes(self, sp):
        I = self.get_input_size(sp)
        O = self.get_output_size(sp)
        hidden = self.hidden_layers_config[sp]
        return [I] + hidden + [O]

    def init_species_weights(self, sp, pop_size):
        layers = self.get_layer_sizes(sp)
        self.weights[sp] = []
        self.biases[sp] = []
        for i in range(len(layers) - 1):
            L_in = layers[i]
            L_out = layers[i+1]
            std = float(np.sqrt(2.0 / L_in))
            w_tensor = torch.randn(pop_size, L_in, L_out, device=DEVICE, dtype=torch.float32) * std
            b_tensor = torch.randn(pop_size, 1, L_out, device=DEVICE, dtype=torch.float32) * (std * 0.5)
            self.weights[sp].append(w_tensor)
            self.biases[sp].append(b_tensor)

    def construct_inputs(self, sp, idx_S):
        N_sp = len(idx_S)
        if N_sp == 0:
            return torch.empty((0, 1, self.get_input_size(sp)), device=DEVICE)
            
        pos_S = self.positions[idx_S]
        headings_S = self.headings[idx_S]
        inputs_list = []
        inputs = self.enabled_inputs[sp]
        
        # Allies Sensor
        if "allies" in inputs:
            ally_feats = torch.zeros((N_sp, 2 * self.n_detect), device=DEVICE)
            if N_sp > 1:
                dists_S = torch.cdist(pos_S, pos_S)
                k_query = min(self.n_detect + 1, N_sp)
                topk_dists, topk_indices = dists_S.topk(k_query, dim=1, largest=False)
                
                ally_dists = topk_dists[:, 1:]
                ally_local_indices = topk_indices[:, 1:]
                
                vision_range = 250.0
                n_pos = pos_S[ally_local_indices]
                dx = n_pos[..., 0] - pos_S[:, None, 0]
                dy = n_pos[..., 1] - pos_S[:, None, 1]
                
                abs_angles = torch.atan2(dy, dx)
                rel_angles = (abs_angles - headings_S[:, None] + np.pi) % (2 * np.pi) - np.pi
                
                ally_feats[:, :2*(k_query-1):2] = torch.clamp(ally_dists / vision_range, 0.0, 1.0)
                ally_feats[:, 1:2*(k_query-1):2] = rel_angles / np.pi
            inputs_list.append(ally_feats)
            
        # Enemy Sensor
        if "enemy" in inputs:
            enemy_feats = torch.zeros((N_sp, 2), device=DEVICE)
            enemy_mask = (self.species != sp)
            if torch.any(enemy_mask):
                enemy_positions = self.positions[enemy_mask]
                dists_E = torch.cdist(pos_S, enemy_positions)
                e_dists, e_indices = dists_E.min(dim=1)
                
                vision_range = 250.0
                closest_enemy_pos = enemy_positions[e_indices]
                dx = closest_enemy_pos[:, 0] - pos_S[:, 0]
                dy = closest_enemy_pos[:, 1] - pos_S[:, 1]
                abs_angles = torch.atan2(dy, dx)
                rel_angles = (abs_angles - headings_S + np.pi) % (2 * np.pi) - np.pi
                
                enemy_feats[:, 0] = torch.clamp(e_dists / vision_range, 0.0, 1.0)
                enemy_feats[:, 1] = rel_angles / np.pi
            else:
                enemy_feats.fill_(1.0)
            inputs_list.append(enemy_feats)
            
        # Food Sensor
        if "food" in inputs:
            food_feats = torch.zeros((N_sp, 2), device=DEVICE)
            if len(self.food_positions) > 0:
                dists_F = torch.cdist(pos_S, self.food_positions)
                f_dists, f_indices = dists_F.min(dim=1)
                
                vision_range = 250.0
                closest_food_pos = self.food_positions[f_indices]
                dx = closest_food_pos[:, 0] - pos_S[:, 0]
                dy = closest_food_pos[:, 1] - pos_S[:, 1]
                abs_angles = torch.atan2(dy, dx)
                rel_angles = (abs_angles - headings_S + np.pi) % (2 * np.pi) - np.pi
                
                food_feats[:, 0] = torch.clamp(f_dists / vision_range, 0.0, 1.0)
                food_feats[:, 1] = rel_angles / np.pi
            else:
                food_feats.fill_(1.0)
            inputs_list.append(food_feats)
            
        # Energy Sensor
        if "energy" in inputs:
            energy_feat = torch.clamp(self.energy[idx_S] / self.max_energy, 0.0, 1.0).unsqueeze(1)
            inputs_list.append(energy_feat)
            
        # Border Proximity Sensor
        if "borders" in inputs:
            border_feats = torch.zeros((N_sp, 4), device=DEVICE)
            left_d = pos_S[:, 0]
            right_d = self.map_size - pos_S[:, 0]
            top_d = pos_S[:, 1]
            bottom_d = self.map_size - pos_S[:, 1]
            
            border_feats[:, 0] = 1.0 - torch.clamp(left_d / 100.0, 0.0, 1.0)
            border_feats[:, 1] = 1.0 - torch.clamp(right_d / 100.0, 0.0, 1.0)
            border_feats[:, 2] = 1.0 - torch.clamp(top_d / 100.0, 0.0, 1.0)
            border_feats[:, 3] = 1.0 - torch.clamp(bottom_d / 100.0, 0.0, 1.0)
            inputs_list.append(border_feats)
            
        # Velocity Sensor
        if "velocity" in inputs:
            vel_feats = torch.zeros((N_sp, 4), device=DEVICE)
            max_speed = 5.0
            
            if N_sp > 1:
                dists_S = torch.cdist(pos_S, pos_S)
                topk_dists, topk_indices = dists_S.topk(2, dim=1, largest=False)
                ally_local_idx = topk_indices[:, 1]
                ally_glob_idx = idx_S[ally_local_idx]
                vel_feats[:, 0:2] = self.velocities[ally_glob_idx] / max_speed
                
            enemy_mask = (self.species != sp)
            if torch.any(enemy_mask):
                enemy_positions = self.positions[enemy_mask]
                enemy_velocities = self.velocities[enemy_mask]
                dists_E = torch.cdist(pos_S, enemy_positions)
                e_dists, e_indices = dists_E.min(dim=1)
                vel_feats[:, 2:4] = enemy_velocities[e_indices] / max_speed
                
            inputs_list.append(vel_feats)
            
        # Memory Sensor
        if "memory" in inputs:
            mem_feats = self.memory[idx_S]
            inputs_list.append(mem_feats)
            
        # Prey Sensor (entities that sp can prey on based on predation_matrix)
        if "prey" in inputs:
            prey_feats = torch.zeros((N_sp, 2), device=DEVICE)
            prey_sp_indices = [other_sp for other_sp in range(self.num_species) if self.predation_matrix[sp, other_sp]]
            if len(prey_sp_indices) > 0:
                prey_mask = torch.zeros_like(self.species, dtype=torch.bool)
                for p_sp in prey_sp_indices:
                    prey_mask |= (self.species == p_sp)
                
                if torch.any(prey_mask):
                    prey_positions = self.positions[prey_mask]
                    dists_P = torch.cdist(pos_S, prey_positions)
                    p_dists, p_indices = dists_P.min(dim=1)
                    
                    vision_range = 250.0
                    closest_prey_pos = prey_positions[p_indices]
                    dx = closest_prey_pos[:, 0] - pos_S[:, 0]
                    dy = closest_prey_pos[:, 1] - pos_S[:, 1]
                    abs_angles = torch.atan2(dy, dx)
                    rel_angles = (abs_angles - headings_S + np.pi) % (2 * np.pi) - np.pi
                    
                    prey_feats[:, 0] = torch.clamp(p_dists / vision_range, 0.0, 1.0)
                    prey_feats[:, 1] = rel_angles / np.pi
                else:
                    prey_feats.fill_(1.0)
            else:
                prey_feats.fill_(1.0)
            inputs_list.append(prey_feats)
            
        # Predator Sensor (entities that prey on sp based on predation_matrix)
        if "predator" in inputs:
            predator_feats = torch.zeros((N_sp, 2), device=DEVICE)
            predator_sp_indices = [other_sp for other_sp in range(self.num_species) if self.predation_matrix[other_sp, sp]]
            if len(predator_sp_indices) > 0:
                predator_mask = torch.zeros_like(self.species, dtype=torch.bool)
                for pred_sp in predator_sp_indices:
                    predator_mask |= (self.species == pred_sp)
                
                if torch.any(predator_mask):
                    predator_positions = self.positions[predator_mask]
                    dists_Pred = torch.cdist(pos_S, predator_positions)
                    pred_dists, pred_indices = dists_Pred.min(dim=1)
                    
                    vision_range = 250.0
                    closest_pred_pos = predator_positions[pred_indices]
                    dx = closest_pred_pos[:, 0] - pos_S[:, 0]
                    dy = closest_pred_pos[:, 1] - pos_S[:, 1]
                    abs_angles = torch.atan2(dy, dx)
                    rel_angles = (abs_angles - headings_S + np.pi) % (2 * np.pi) - np.pi
                    
                    predator_feats[:, 0] = torch.clamp(pred_dists / vision_range, 0.0, 1.0)
                    predator_feats[:, 1] = rel_angles / np.pi
                else:
                    predator_feats.fill_(1.0)
            else:
                predator_feats.fill_(1.0)
            inputs_list.append(predator_feats)
            
        X_S = torch.cat(inputs_list, dim=1)
        return X_S.unsqueeze(1)

    def save_species_weights(self, sp, filepath):
        """Save weights of the single agent of species sp that lived the longest (highest age)."""
        idx_S = torch.where(self.species == sp)[0]
        if len(idx_S) == 0:
            return False, "Nenhum agente vivo nesta espécie para salvar pesos."
            
        try:
            best_local_idx = torch.argmax(self.age[idx_S]).item()
            save_dict = {
                "enabled_inputs": np.array(self.enabled_inputs[sp]),
                "hidden_layers_config": np.array(self.hidden_layers_config[sp]),
            }
            
            for i in range(len(self.weights[sp])):
                w_np = self.weights[sp][i][best_local_idx:best_local_idx+1].cpu().numpy()
                b_np = self.biases[sp][i][best_local_idx:best_local_idx+1].cpu().numpy()
                save_dict[f"weights_{i}"] = w_np
                save_dict[f"biases_{i}"] = b_np
                
            np.savez(filepath, **save_dict)
            return True, f"Pesos do melhor agente da espécie {SPECIES_NAMES[sp]} (Idade: {int(self.age[idx_S[best_local_idx]].item())} ticks) salvos com sucesso!"
        except Exception as e:
            return False, f"Erro ao salvar pesos: {str(e)}"

    def load_species_weights(self, sp, filepath, num_sp=None, mutate_clones=False):
        """Load single-agent neural network weights, configuration, and replicate them across species sp."""
        try:
            weights_loaded = []
            biases_loaded = []
            
            with np.load(filepath) as data:
                self.enabled_inputs[sp] = list(data['enabled_inputs'])
                self.enabled_inputs[sp] = [str(x) for x in self.enabled_inputs[sp]]
                
                self.hidden_layers_config[sp] = list(data['hidden_layers_config'])
                self.hidden_layers_config[sp] = [int(x) for x in self.hidden_layers_config[sp]]
                
                self.next_enabled_inputs[sp] = list(self.enabled_inputs[sp])
                self.next_hidden_layers_config[sp] = list(self.hidden_layers_config[sp])
                
                i = 0
                while f"weights_{i}" in data:
                    w_np = data[f"weights_{i}"]
                    b_np = data[f"biases_{i}"]
                    if w_np.ndim == 2:
                        w_np = np.expand_dims(w_np, axis=0)
                        b_np = np.expand_dims(b_np, axis=0)
                    
                    w_tensor = torch.from_numpy(w_np).float().to(DEVICE)
                    b_tensor = torch.from_numpy(b_np).float().to(DEVICE)
                    
                    weights_loaded.append(w_tensor)
                    biases_loaded.append(b_tensor)
                    i += 1
                
            if len(weights_loaded) == 0:
                return False, "O arquivo não contém pesos válidos."
                
            if num_sp is None:
                num_sp = int(torch.sum(self.species == sp).item())
                if num_sp == 0:
                    num_sp = getattr(self, "default_pop_size", DEFAULT_POP_SIZE)
                
            keep_mask = (self.species != sp)
            self.positions = self.positions[keep_mask]
            self.velocities = self.velocities[keep_mask]
            self.headings = self.headings[keep_mask]
            self.species = self.species[keep_mask]
            self.energy = self.energy[keep_mask]
            self.age = self.age[keep_mask]
            self.memory = self.memory[keep_mask]
            
            new_pos = torch.rand(num_sp, 2, device=DEVICE) * (self.map_size - 200) + 100
            new_vel = torch.zeros((num_sp, 2), device=DEVICE, dtype=torch.float32)
            new_heads = torch.rand(num_sp, device=DEVICE) * (2 * np.pi)
            new_species = torch.full((num_sp,), sp, dtype=torch.int32, device=DEVICE)
            new_energy = torch.full((num_sp,), 100.0, dtype=torch.float32, device=DEVICE)
            new_age = torch.zeros(num_sp, dtype=torch.float32, device=DEVICE)
            new_memory = torch.zeros((num_sp, 2), dtype=torch.float32, device=DEVICE)
            
            self.positions = torch.cat([self.positions, new_pos], dim=0)
            self.velocities = torch.cat([self.velocities, new_vel], dim=0)
            self.headings = torch.cat([self.headings, new_heads], dim=0)
            self.species = torch.cat([self.species, new_species], dim=0)
            self.energy = torch.cat([self.energy, new_energy], dim=0)
            self.age = torch.cat([self.age, new_age], dim=0)
            self.memory = torch.cat([self.memory, new_memory], dim=0)
            
            self.weights[sp] = []
            self.biases[sp] = []
            for i in range(len(weights_loaded)):
                w_base = weights_loaded[i].repeat(num_sp, 1, 1)
                b_base = biases_loaded[i].repeat(num_sp, 1, 1)
                if mutate_clones and num_sp > 1:
                    w_mut = torch.randn_like(w_base[1:]) * self.mutation_rate
                    b_mut = torch.randn_like(b_base[1:]) * self.mutation_rate
                    w_base[1:] += w_mut
                    b_base[1:] += b_mut
                self.weights[sp].append(w_base)
                self.biases[sp].append(b_base)
                
            return True, f"Pesos do melhor agente carregados com sucesso! {num_sp} indivíduos da espécie {SPECIES_NAMES[sp]} iniciados com estes pesos e estrutura reconstruída."
        except Exception as e:
            return False, f"Erro ao carregar pesos: {str(e)}"

    def reset_species_weights(self, sp):
        """Reset weights of species sp to random values matching its size."""
        idx_S = torch.where(self.species == sp)[0]
        num_sp = len(idx_S)
        if num_sp == 0:
            return False, "Nenhum agente vivo nesta espécie para reiniciar pesos."
            
        self.init_species_weights(sp, num_sp)
        return True, f"Pesos da espécie {SPECIES_NAMES[sp]} reiniciados para valores aleatórios com sucesso!"

    def apply_population_control(self, max_pop_threshold, keep_percentage):
        """
        If the population of any species exceeds max_pop_threshold,
        keep only the top keep_percentage of agents from that species (the ones with highest age)
        and remove the rest.
        """
        N = len(self.positions)
        if N == 0:
            return
            
        keep_mask = torch.ones(N, dtype=torch.bool, device=DEVICE)
        culled_any = False
        
        for sp in range(self.num_species):
            idx_S = torch.where(self.species == sp)[0]
            count = len(idx_S)
            if count > max_pop_threshold:
                culled_any = True
                n_keep = max(1, int(count * (keep_percentage / 100.0)))
                # Sort indices of this species by age descending
                sorted_local_indices = torch.argsort(self.age[idx_S], descending=True)
                discard_local_indices = sorted_local_indices[n_keep:]
                
                # Update PyTorch weights for this species
                sp_keep_mask = torch.ones(count, dtype=torch.bool, device=DEVICE)
                sp_keep_mask[discard_local_indices] = False
                
                for i in range(len(self.weights[sp])):
                    self.weights[sp][i] = self.weights[sp][i][sp_keep_mask]
                    self.biases[sp][i] = self.biases[sp][i][sp_keep_mask]
                    
                # Mark global indices as discarded
                discard_glob_indices = idx_S[discard_local_indices]
                keep_mask[discard_glob_indices] = False
                
                print(f"[Controle Populacional] Espécie {SPECIES_NAMES[sp]} excedeu o limite ({count} > {max_pop_threshold}). Reduzida para {n_keep} indivíduos (os mais velhos).")
                
        if culled_any:
            self.positions = self.positions[keep_mask]
            self.velocities = self.velocities[keep_mask]
            self.headings = self.headings[keep_mask]
            self.species = self.species[keep_mask]
            self.energy = self.energy[keep_mask]
            self.age = self.age[keep_mask]
            self.memory = self.memory[keep_mask]

    def step(self):
        N = len(self.positions)
        if N == 0:
            return
            
        # Increment age for all active agents
        self.age += 1.0
        
        # Update food array size if needed
        self.update_food_count()
        
        # Clear combat visual events from previous frame
        self.combat_events = []

        # 2. Perceptions (Sensors) & 3. Vectorized Neural Network execution (Feedforward per species)
        global_indices_by_sp = {}
        for sp in range(self.num_species):
            global_indices_by_sp[sp] = torch.where(self.species == sp)[0]
            
        movement_decisions = torch.zeros((N, 2), device=DEVICE, dtype=torch.float32)
        for sp in range(self.num_species):
            idx_S = global_indices_by_sp[sp]
            if len(idx_S) == 0:
                continue
                
            # Construct inputs dynamically
            X_S = self.construct_inputs(sp, idx_S)
            
            # Propagate through layers on GPU
            with torch.no_grad():
                val = X_S
                for i in range(len(self.weights[sp]) - 1):
                    val = torch.tanh(val @ self.weights[sp][i] + self.biases[sp][i])
                nn_out = torch.tanh(val @ self.weights[sp][-1] + self.biases[sp][-1])
                
            # Extract steering & thrust decisions (first 2 outputs)
            movement_decisions[idx_S] = nn_out[:, 0, :2]
            
            # If memory is enabled, update state (last 2 outputs)
            if "memory" in self.enabled_inputs[sp]:
                self.memory[idx_S] = nn_out[:, 0, 2:4]

        # 4. Movement Physics & Metabolic Cost
        steer = movement_decisions[:, 0]
        thrust = (movement_decisions[:, 1] + 1.0) / 2.0  # normalize from [-1, 1] to [0, 1]
        
        # Physics configurations
        max_turn_rate = 0.15  # rad per frame
        max_speed = 3.5       # units per frame
        damping = 0.85
        
        # Update headings
        self.headings = (self.headings + steer * max_turn_rate) % (2 * np.pi)
        
        # Calculate thrust acceleration forces
        ax = torch.cos(self.headings) * thrust * 1.2
        ay = torch.sin(self.headings) * thrust * 1.2
        
        # Update velocities with momentum and damping
        self.velocities[:, 0] = (self.velocities[:, 0] + ax) * damping
        self.velocities[:, 1] = (self.velocities[:, 1] + ay) * damping
        
        # Update positions
        self.positions += self.velocities
        
        # Bounce off boundaries
        margin = 15
        left_bound = margin
        right_bound = self.map_size - margin
        top_bound = margin
        bottom_bound = self.map_size - margin
        
        # Detect boundary hits and reflect velocity/clamp position
        x_hits_left = self.positions[:, 0] < left_bound
        self.positions[x_hits_left, 0] = left_bound
        self.velocities[x_hits_left, 0] *= -1
        self.headings[x_hits_left] = np.pi - self.headings[x_hits_left]

        x_hits_right = self.positions[:, 0] > right_bound
        self.positions[x_hits_right, 0] = right_bound
        self.velocities[x_hits_right, 0] *= -1
        self.headings[x_hits_right] = np.pi - self.headings[x_hits_right]
        
        y_hits_top = self.positions[:, 1] < top_bound
        self.positions[y_hits_top, 1] = top_bound
        self.velocities[y_hits_top, 1] *= -1
        self.headings[y_hits_top] = -self.headings[y_hits_top]

        y_hits_bottom = self.positions[:, 1] > bottom_bound
        self.positions[y_hits_bottom, 1] = bottom_bound
        self.velocities[y_hits_bottom, 1] *= -1
        self.headings[y_hits_bottom] = -self.headings[y_hits_bottom]
        
        self.headings = self.headings % (2 * np.pi)

        # Deduct metabolism energy cost
        metabolic_loss = self.base_metabolic_cost + (thrust * 0.15) + (torch.abs(steer) * 0.05)
        self.energy -= metabolic_loss

        # 5. Food Collisions & Feeding
        if len(self.food_positions) > 0:
            dists_F = torch.cdist(self.positions, self.food_positions)
            in_range = dists_F < self.food_collision_radius
            agent_indices, food_indices = torch.where(in_range)
            
            eaten_food = set()
            eaten_agents = set()
            for a_idx, f_idx in zip(agent_indices.tolist(), food_indices.tolist()):
                a_sp = self.species[a_idx].item()
                if self.can_eat_map_food[a_sp]:
                    if f_idx not in eaten_food and a_idx not in eaten_agents:
                        eaten_food.add(f_idx)
                        eaten_agents.add(a_idx)
                        self.energy[a_idx] = min(self.energy[a_idx] + self.food_energy, self.max_energy)
            
            if len(eaten_food) > 0:
                eaten_list = list(eaten_food)
                new_food = torch.rand(len(eaten_list), 2, device=DEVICE) * (self.map_size - 50) + 25
                self.food_positions[eaten_list] = new_food

        # 6. Combat and Conflict Resolution
        combat_dead = torch.zeros(N, dtype=torch.bool, device=DEVICE)
        if self.combat_enabled:
            dists_A = torch.cdist(self.positions, self.positions)
            in_combat_range = dists_A < self.attack_radius
            
            combat_order = torch.randperm(N, device=DEVICE).tolist()
            for i in combat_order:
                if combat_dead[i] or self.energy[i] <= 0:
                    continue
                
                victim_sp = self.species[i].item()
                neighbors = torch.where(in_combat_range[i])[0].tolist()
                
                attackers = [n for n in neighbors if n != i and not combat_dead[n] and self.energy[n] > 0 and self.predation_matrix[self.species[n].item(), victim_sp]]
                
                if len(attackers) > 0:
                    attacker_species = self.species[attackers]
                    unique_atk_sp, counts = torch.unique(attacker_species, return_counts=True)
                    
                    best_atk_sp_idx = torch.argmax(counts)
                    chosen_atk_sp = unique_atk_sp[best_atk_sp_idx].item()
                    
                    atk_group = [n for n in attackers if self.species[n] == chosen_atk_sp]
                    k = len(atk_group)
                    
                    if k > 0:
                        ev = self.energy[i].item()
                        cost = ev / k
                        reward = float(self.kill_reward_matrix[chosen_atk_sp, victim_sp]) / k
                        
                        self.combat_events.append((self.positions[i].cpu().numpy(), SPECIES_COLORS[chosen_atk_sp], SPECIES_COLORS[victim_sp], k))
                        
                        for attacker in atk_group:
                            new_e = self.energy[attacker].item() - cost + reward
                            if new_e <= 0:
                                self.energy[attacker] = 0.0
                                combat_dead[attacker] = True
                            else:
                                self.energy[attacker] = min(new_e, self.max_energy)
                                
                        self.energy[i] = 0.0
                        combat_dead[i] = True

        # Combine combat deaths and natural starvation (energy <= 0)
        dead_mask = (self.energy <= 0.0) | combat_dead
        alive_mask = ~dead_mask
        
        # 7. Reproductions (Asexual Cloning with Mutation)
        repro_mask = alive_mask & (self.energy > self.reproduce_threshold)
        repro_indices = torch.where(repro_mask)[0]
        
        num_clones = len(repro_indices)
        if num_clones > 0:
            self.energy[repro_indices] = torch.clamp((self.energy[repro_indices] - self.reproduce_cost) * 0.5, min=1.0)
            
            child_pos = self.positions[repro_indices] + torch.randn(num_clones, 2, device=DEVICE) * 5.0
            child_pos = torch.clamp(child_pos, margin, self.map_size - margin)
            child_vel = torch.zeros(num_clones, 2, device=DEVICE)
            child_heads = (self.headings[repro_indices] + torch.rand(num_clones, device=DEVICE) * (np.pi/2) - (np.pi/4)) % (2 * np.pi)
            child_sp = self.species[repro_indices]
            child_energy = self.energy[repro_indices]
            child_age = torch.zeros(num_clones, device=DEVICE, dtype=torch.float32)
            child_memory = torch.zeros(num_clones, 2, device=DEVICE, dtype=torch.float32)
            
            for sp in range(self.num_species):
                sp_repro_mask = (self.species[repro_indices] == sp)
                sp_repro_indices = repro_indices[sp_repro_mask]
                
                num_sp_clones = len(sp_repro_indices)
                if num_sp_clones > 0:
                    idx_S = torch.where(self.species == sp)[0]
                    rel_parent_indices = (idx_S[:, None] == sp_repro_indices).nonzero()[:, 0]
                    
                    for i in range(len(self.weights[sp])):
                        W_parent = self.weights[sp][i][rel_parent_indices]
                        B_parent = self.biases[sp][i][rel_parent_indices]
                        
                        W_mut = W_parent + torch.randn_like(W_parent) * self.mutation_rate
                        B_mut = B_parent + torch.randn_like(B_parent) * self.mutation_rate
                        
                        self.weights[sp][i] = torch.cat([self.weights[sp][i], W_mut], dim=0)
                        self.biases[sp][i] = torch.cat([self.biases[sp][i], B_mut], dim=0)
            
            self.positions = torch.cat([self.positions, child_pos], dim=0)
            self.velocities = torch.cat([self.velocities, child_vel], dim=0)
            self.headings = torch.cat([self.headings, child_heads], dim=0)
            self.species = torch.cat([self.species, child_sp], dim=0)
            self.energy = torch.cat([self.energy, child_energy], dim=0)
            self.age = torch.cat([self.age, child_age], dim=0)
            self.memory = torch.cat([self.memory, child_memory], dim=0)
            
            alive_mask = torch.cat([alive_mask, torch.ones(num_clones, dtype=torch.bool, device=DEVICE)], dim=0)

        # Check for species that are going extinct in this step (before pruning)
        extinct_this_step = []
        if self.save_on_extinction or self.auto_reintroduce:
            for sp in range(self.num_species):
                idx_S = torch.where(self.species == sp)[0]
                if len(idx_S) > 0 and torch.sum(alive_mask[idx_S]) == 0:
                    extinct_this_step.append(sp)

        # Auto-save weights on extinction if save_on_extinction OR auto_reintroduce option is enabled
        if (self.save_on_extinction or self.auto_reintroduce) and len(extinct_this_step) > 0:
            import os
            os.makedirs("Pesos", exist_ok=True)
            for sp in extinct_this_step:
                filepath = os.path.join("Pesos", f"ultimo_peso_{SPECIES_NAMES[sp].lower()}.npz")
                success, msg = self.save_species_weights(sp, filepath)
                if success:
                    print(f"[Extinção] {msg}")
                else:
                    print(f"[Extinção] Falha ao salvar pesos para {SPECIES_NAMES[sp]}: {msg}")

        # 8. Death Pruning (Filter alive agents)
        for sp in range(self.num_species):
            idx_S = torch.where(self.species == sp)[0]
            if len(idx_S) > 0:
                sp_survivor_mask = alive_mask[idx_S]
                for i in range(len(self.weights[sp])):
                    self.weights[sp][i] = self.weights[sp][i][sp_survivor_mask]
                    self.biases[sp][i] = self.biases[sp][i][sp_survivor_mask]

        self.positions = self.positions[alive_mask]
        self.velocities = self.velocities[alive_mask]
        self.headings = self.headings[alive_mask]
        self.species = self.species[alive_mask]
        self.energy = self.energy[alive_mask]
        self.age = self.age[alive_mask]
        self.memory = self.memory[alive_mask]

        # Auto-reintroduce extinct species if option is enabled
        if self.auto_reintroduce and len(extinct_this_step) > 0:
            import os
            for sp in extinct_this_step:
                filepath = os.path.join("Pesos", f"ultimo_peso_{SPECIES_NAMES[sp].lower()}.npz")
                if os.path.exists(filepath):
                    self.load_species_weights(sp, filepath, num_sp=self.reintroduce_size, mutate_clones=True)
                    print(f"[Reintrodução] {self.reintroduce_size} indivíduos da espécie {SPECIES_NAMES[sp]} reintroduzidos com pesos do último sobrevivente (clone + mutações).")
                else:
                    print(f"[Reintrodução] Arquivo {filepath} não encontrado. Reintroduzindo {self.reintroduce_size} indivíduos com pesos aleatórios.")
                    num_sp = self.reintroduce_size
                    new_pos = torch.rand(num_sp, 2, device=DEVICE) * (self.map_size - 200) + 100
                    new_vel = torch.zeros((num_sp, 2), device=DEVICE, dtype=torch.float32)
                    new_heads = torch.rand(num_sp, device=DEVICE) * (2 * np.pi)
                    new_species = torch.full((num_sp,), sp, dtype=torch.int32, device=DEVICE)
                    new_energy = torch.full((num_sp,), 100.0, dtype=torch.float32, device=DEVICE)
                    new_age = torch.zeros(num_sp, dtype=torch.float32, device=DEVICE)
                    new_memory = torch.zeros((num_sp, 2), dtype=torch.float32, device=DEVICE)
                    
                    self.positions = torch.cat([self.positions, new_pos], dim=0)
                    self.velocities = torch.cat([self.velocities, new_vel], dim=0)
                    self.headings = torch.cat([self.headings, new_heads], dim=0)
                    self.species = torch.cat([self.species, new_species], dim=0)
                    self.energy = torch.cat([self.energy, new_energy], dim=0)
                    self.age = torch.cat([self.age, new_age], dim=0)
                    self.memory = torch.cat([self.memory, new_memory], dim=0)
                    
                    self.init_species_weights(sp, num_sp)

        # Apply population control if enabled
        if self.population_control_enabled:
            self.apply_population_control(self.max_pop_threshold, self.keep_percentage)

        # 9. Record stats
        self.ticks += 1
        if self.ticks % 20 == 0:
            self.history["ticks"].append(self.ticks)
            for sp in range(self.num_species):
                self.history["populations"][sp].append(int(torch.sum(self.species == sp).item()))
            
            # Keep history limited to the last 150 entries to avoid memory growth
            if len(self.history["ticks"]) > 150:
                self.history["ticks"].pop(0)
                for sp in range(self.num_species):
                    while len(self.history["populations"][sp]) > 150:
                        self.history["populations"][sp].pop(0)


class SimulationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Evolução Artificial: Aquário Digital")
        self.root.configure(bg="#1e1e2e")
        self.root.geometry("1200x850")
        self.root.resizable(True, True)
        
        # Initialize simulation
        self.sim = Simulation()
        self.next_num_species = self.sim.num_species
        self.next_pop_size = getattr(self.sim, "default_pop_size", 25)
        self.next_map_size = self.sim.map_size
        self.is_running = False
        self.sim_speed = 1  # ticks per render frame
        self.last_fps_time = time.time()
        self.frame_count = 0
        self.current_fps = 0
        
        # Setup Notebook Tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        self.sim_tab = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(self.sim_tab, text=" Simulação ")
        
        self.arch_tab = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(self.arch_tab, text=" Editor de Arquitetura ")
        
        self.food_web_tab = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(self.food_web_tab, text=" Cadeia Alimentar & Dieta ")
        
        self.setup_ui()
        self.setup_architecture_tab()
        self.setup_food_web_tab()
        self.load_auto_scenario_on_startup()
        self.update_model_species_combo()
        self.update_loop()

    def setup_ui(self):
        # Configure modern styles
        style = ttk.Style()
        style.theme_use("clam")
        
        # Dark Theme Configuration
        style.configure(".", bg="#1e1e2e", fg="#cdd6f4", font=("Segoe UI", 10))
        style.configure("TFrame", background="#1e1e2e")
        style.configure("TLabelframe", background="#181825", foreground="#cdd6f4", bordercolor="#45475a")
        style.configure("TLabelframe.Label", background="#181825", foreground="#cdd6f4", font=("Segoe UI", 10, "bold"))
        style.configure("TButton", background="#313244", foreground="#cdd6f4", borderwidth=0, focuscolor="none")
        style.map("TButton", background=[("active", "#45475a"), ("pressed", "#585b70")])
        style.configure("Play.TButton", background="#a6e3a1", foreground="#11111b", font=("Segoe UI", 10, "bold"))
        style.map("Play.TButton", background=[("active", "#94e2d5")])
        style.configure("Danger.TButton", background="#f38ba8", foreground="#11111b", font=("Segoe UI", 10, "bold"))
        style.map("Danger.TButton", background=[("active", "#eba0ac")])
        style.configure("TLabel", background="#181825", foreground="#cdd6f4")
        
        # Main layout panels
        self.main_pane = ttk.Panedwindow(self.sim_tab, orient=tk.HORIZONTAL)
        self.main_pane.pack(fill=tk.BOTH, expand=True)
        
        # Left Panel: Simulation Canvas
        self.canvas_frame = tk.Frame(self.main_pane, bg="#11111b")
        self.main_pane.add(self.canvas_frame, weight=3)
        
        self.canvas = tk.Canvas(
            self.canvas_frame, 
            width=MAP_SIZE, 
            height=MAP_SIZE, 
            bg="#11111b", 
            bd=0, 
            highlightthickness=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Right Panel Container Frame
        self.right_container = ttk.Frame(self.main_pane, style="TFrame")
        
        self.control_scroll_canvas = tk.Canvas(self.right_container, bg="#181825", bd=0, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self.right_container, orient="vertical", command=self.control_scroll_canvas.yview)
        
        # Pack canvas on the left, scrollbar on the right
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.control_scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.right_panel = ttk.Frame(self.control_scroll_canvas, style="TFrame")
        self.right_panel.bind(
            "<Configure>",
            lambda e: self.control_scroll_canvas.configure(
                scrollregion=self.control_scroll_canvas.bbox("all")
            )
        )
        
        # Keep track of window item
        self.canvas_window = self.control_scroll_canvas.create_window((0, 0), window=self.right_panel, anchor="nw")
        self.control_scroll_canvas.configure(yscrollcommand=self.scrollbar.set)
        
        # Update width of inner frame to match canvas width dynamically, avoiding cutting off widgets
        def on_canvas_configure(event):
            self.control_scroll_canvas.itemconfig(self.canvas_window, width=event.width)
        self.control_scroll_canvas.bind("<Configure>", on_canvas_configure)
        
        # Mouse wheel scroll bindings
        def on_mouse_wheel(event):
            self.control_scroll_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            
        def _bind_mousewheel(event):
            self.control_scroll_canvas.bind_all("<MouseWheel>", on_mouse_wheel)
            
        def _unbind_mousewheel(event):
            self.control_scroll_canvas.unbind_all("<MouseWheel>")
            
        self.control_scroll_canvas.bind("<Enter>", _bind_mousewheel)
        self.control_scroll_canvas.bind("<Leave>", _unbind_mousewheel)
        
        # Add container to main pane
        self.main_pane.add(self.right_container, weight=1)
        
        # --- Inside Right Panel: Widgets ---
        
        # 1. Title
        title_lbl = tk.Label(
            self.right_panel, 
            text="AQUÁRIO EVOLUTIVO", 
            font=("Segoe UI", 16, "bold"), 
            bg="#181825", 
            fg="#f5c2e7"
        )
        title_lbl.pack(fill=tk.X, padx=15, pady=(15, 5))
        
        subtitle_lbl = tk.Label(
            self.right_panel, 
            text="Simulação Ecológica por Rede Neural & SoA", 
            font=("Segoe UI", 9, "italic"), 
            bg="#181825", 
            fg="#a6adc8"
        )
        subtitle_lbl.pack(fill=tk.X, padx=15, pady=(0, 15))
        
        # 2. Control Buttons Frame
        btn_frame = ttk.LabelFrame(self.right_panel, text=" Controles Básicos ", style="TLabelframe")
        btn_frame.pack(fill=tk.X, padx=15, pady=5)
        
        self.play_btn = ttk.Button(btn_frame, text="Iniciar", style="Play.TButton", command=self.toggle_play)
        self.play_btn.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        
        step_btn = ttk.Button(btn_frame, text="Passo a Passo", command=self.step_one_frame)
        step_btn.grid(row=0, column=1, padx=10, pady=10, sticky="ew")
        
        reset_btn = ttk.Button(btn_frame, text="Reiniciar", style="Danger.TButton", command=self.reset_sim)
        reset_btn.grid(row=1, column=0, columnspan=2, padx=10, pady=(0, 10), sticky="ew")
        
        btn_frame.columnconfigure(0, weight=1)
        btn_frame.columnconfigure(1, weight=1)

        # 2a. Scenario Persistence & Management Frame
        scenario_frame = ttk.LabelFrame(self.right_panel, text=" Gerenciamento de Cenários Completo ", style="TLabelframe")
        scenario_frame.pack(fill=tk.X, padx=15, pady=5)
        
        sc_btn_frame = tk.Frame(scenario_frame, bg="#181825")
        sc_btn_frame.pack(fill=tk.X, padx=10, pady=5)
        
        save_sc_btn = ttk.Button(sc_btn_frame, text="Salvar Cenário (JSON)", command=self.save_scenario_dialog)
        save_sc_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        
        load_sc_btn = ttk.Button(sc_btn_frame, text="Carregar Cenário (JSON)", command=self.load_scenario_dialog)
        load_sc_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 0))
        
        sc_btn_frame2 = tk.Frame(scenario_frame, bg="#181825")
        sc_btn_frame2.pack(fill=tk.X, padx=10, pady=(0, 5))
        
        set_default_sc_btn = ttk.Button(sc_btn_frame2, text="Definir como Padrão", command=self.set_user_default_scenario)
        set_default_sc_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        
        factory_reset_btn = ttk.Button(sc_btn_frame2, text="Restaurar Fábrica", style="Danger.TButton", command=self.factory_reset_scenario)
        factory_reset_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 0))
        
        # 2b. Initialization Config Frame (for next reset)
        init_frame = ttk.LabelFrame(self.right_panel, text=" Configuração do Próximo Reset ", style="TLabelframe")
        init_frame.pack(fill=tk.X, padx=15, pady=5)
        
        # Number of Species scale
        self.num_species_scale = self.create_slider(
            init_frame, "Número de Espécies", 1, 6, self.sim.num_species,
            self.change_init_species, is_int=True
        )
        # Points per Species scale
        self.pop_size_scale = self.create_slider(
            init_frame, "Pontos por Espécie", 5, 100, self.sim.default_pop_size,
            self.change_init_pop_size, is_int=True
        )
        # Map Size scale
        self.map_size_scale = self.create_slider(
            init_frame, "Tamanho do Mapa (Pixels)", 400, 1600, self.sim.map_size,
            self.change_init_map_size, is_int=True
        )
        
        # 2c. Neural Models & Weights Frame
        model_frame = ttk.LabelFrame(self.right_panel, text=" Modelos & Pesos Neurais ", style="TLabelframe")
        model_frame.pack(fill=tk.X, padx=15, pady=5)
        
        tk.Label(model_frame, text="Selecionar Espécie:", bg="#181825", fg="#bac2de").pack(anchor="w", padx=10, pady=(5, 0))
        self.model_species_var = tk.StringVar()
        self.model_species_combo = ttk.Combobox(model_frame, textvariable=self.model_species_var, state="readonly")
        self.model_species_combo.pack(fill=tk.X, padx=10, pady=(2, 5))
        self.model_species_combo.bind("<<ComboboxSelected>>", self.on_model_species_change)
        
        # Read-only architecture display frame
        self.arch_display_frame = tk.Frame(model_frame, bg="#181825")
        self.arch_display_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.arch_lbl_inputs = tk.Label(self.arch_display_frame, text="Entradas: -", font=("Segoe UI", 9), bg="#181825", fg="#a6adc8", anchor="w", justify=tk.LEFT)
        self.arch_lbl_inputs.pack(fill=tk.X, pady=1)
        
        self.arch_lbl_layers = tk.Label(self.arch_display_frame, text="Camadas Ocultas: -", font=("Segoe UI", 9), bg="#181825", fg="#a6adc8", anchor="w", justify=tk.LEFT)
        self.arch_lbl_layers.pack(fill=tk.X, pady=1)
        
        self.arch_lbl_shape = tk.Label(self.arch_display_frame, text="Formato Rede: -", font=("Segoe UI", 9), bg="#181825", fg="#f5c2e7", anchor="w", justify=tk.LEFT)
        self.arch_lbl_shape.pack(fill=tk.X, pady=1)
        
        s_btn_frame = tk.Frame(model_frame, bg="#181825")
        s_btn_frame.pack(fill=tk.X, padx=10, pady=5)
        
        save_w_btn = ttk.Button(s_btn_frame, text="Salvar Pesos", command=self.save_weights_dialog)
        save_w_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        
        load_w_btn = ttk.Button(s_btn_frame, text="Carregar Pesos", command=self.load_weights_dialog)
        load_w_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 0))
        
        reset_w_btn = ttk.Button(model_frame, text="Reiniciar Pesos (Valores Aleatórios)", style="Danger.TButton", command=self.reset_weights_dialog)
        reset_w_btn.pack(fill=tk.X, padx=10, pady=(0, 10))
        
        # 3. Dynamic Variables Frame (Sliders)
        vars_frame = ttk.LabelFrame(self.right_panel, text=" Variáveis Dinâmicas ", style="TLabelframe")
        vars_frame.pack(fill=tk.X, padx=15, pady=5)
        
        # Speed slider
        self.speed_scale = self.create_slider(
            vars_frame, "Velocidade de Processamento (Ticks/Frame)", 1, 20, 1, 
            self.change_speed, is_int=True
        )
        # Food count
        self.food_count_scale = self.create_slider(
            vars_frame, "Quantidade de Comida no Mapa", 10, 300, self.sim.food_count,
            self.change_food_count, is_int=True
        )
        # Food energy
        self.food_energy_scale = self.create_slider(
            vars_frame, "Valor Energético da Comida", 1.0, 50.0, self.sim.food_energy,
            self.change_food_energy
        )
        # Kill reward
        self.kill_reward_scale = self.create_slider(
            vars_frame, "Valor Energético de Abate (Prey)", 10.0, 200.0, self.sim.kill_reward,
            self.change_kill_reward
        )
        # Attack radius
        self.attack_rad_scale = self.create_slider(
            vars_frame, "Raio de Ataque (Distância)", 5.0, 50.0, self.sim.attack_radius,
            self.change_attack_radius
        )
        # Mutation rate
        self.mutation_scale = self.create_slider(
            vars_frame, "Taxa de Mutação Neural (Ruído)", 0.01, 0.5, self.sim.mutation_rate,
            self.change_mutation_rate
        )
        # Detected allies n_detect
        self.n_detect_scale = self.create_slider(
            vars_frame, "Nº de Aliados que Consegue Detectar (n)", 1, 5, self.sim.n_detect,
            self.change_n_detect, is_int=True
        )
        # Base metabolic cost
        self.metabolism_scale = self.create_slider(
            vars_frame, "Gasto Metabólico Base", 0.01, 0.3, self.sim.base_metabolic_cost,
            self.change_metabolism
        )
        # Reproduction threshold
        self.reproduce_threshold_scale = self.create_slider(
            vars_frame, "Limiar de Energia para Reprodução", 100.0, 300.0, self.sim.reproduce_threshold,
            self.change_reproduce_threshold
        )
        # Reproduction cost
        self.reproduce_cost_scale = self.create_slider(
            vars_frame, "Custo Energético de Reprodução", 0.0, 100.0, self.sim.reproduce_cost,
            self.change_reproduce_cost
        )
        
        # Combat enabled checkbox
        self.combat_enabled_var = tk.BooleanVar(value=self.sim.combat_enabled)
        self.combat_enabled_chk = tk.Checkbutton(
            vars_frame, 
            text="Habilitar Combate entre Espécies", 
            variable=self.combat_enabled_var,
            command=self.change_combat_enabled,
            bg="#181825",
            fg="#cdd6f4",
            selectcolor="#313244",
            activebackground="#1e1e2e",
            activeforeground="#cdd6f4"
        )
        self.combat_enabled_chk.pack(anchor="w", padx=10, pady=2)
        
        # Save weights on extinction checkbox
        self.save_on_extinction_var = tk.BooleanVar(value=self.sim.save_on_extinction)
        self.save_on_extinction_chk = tk.Checkbutton(
            vars_frame, 
            text="Salvar Último Peso antes da Extinção", 
            variable=self.save_on_extinction_var,
            command=self.change_save_on_extinction,
            bg="#181825",
            fg="#cdd6f4",
            selectcolor="#313244",
            activebackground="#1e1e2e",
            activeforeground="#cdd6f4"
        )
        self.save_on_extinction_chk.pack(anchor="w", padx=10, pady=2)
        
        # Auto-reintroduce checkbox
        self.auto_reintroduce_var = tk.BooleanVar(value=self.sim.auto_reintroduce)
        self.auto_reintroduce_chk = tk.Checkbutton(
            vars_frame, 
            text="Auto-Reintroduzir Pontos na Extinção", 
            variable=self.auto_reintroduce_var,
            command=self.change_auto_reintroduce,
            bg="#181825",
            fg="#cdd6f4",
            selectcolor="#313244",
            activebackground="#1e1e2e",
            activeforeground="#cdd6f4"
        )
        self.auto_reintroduce_chk.pack(anchor="w", padx=10, pady=2)
        
        # Reintroduction size slider
        self.reintroduce_size_scale = self.create_slider(
            vars_frame, "Qtd. Reintrodução na Extinção (n)", 5, 100, self.sim.reintroduce_size,
            self.change_reintroduce_size, is_int=True
        )
        
        # Population control enabled checkbox
        self.population_control_enabled_var = tk.BooleanVar(value=self.sim.population_control_enabled)
        self.population_control_enabled_chk = tk.Checkbutton(
            vars_frame, 
            text="Habilitar Controle Populacional (Culling)", 
            variable=self.population_control_enabled_var,
            command=self.change_population_control_enabled,
            bg="#181825",
            fg="#cdd6f4",
            selectcolor="#313244",
            activebackground="#1e1e2e",
            activeforeground="#cdd6f4"
        )
        self.population_control_enabled_chk.pack(anchor="w", padx=10, pady=2)
        
        # Max pop threshold slider
        self.max_pop_threshold_scale = self.create_slider(
            vars_frame, "Limite Populacional (x)", 10, 300, self.sim.max_pop_threshold,
            self.change_max_pop_threshold, is_int=True
        )
        
        # Keep percentage slider
        self.keep_percentage_scale = self.create_slider(
            vars_frame, "Porcentagem a Manter (y%)", 5.0, 90.0, self.sim.keep_percentage,
            self.change_keep_percentage
        )
        
        # Button to restore default parameters
        restore_p_btn = ttk.Button(vars_frame, text="Restaurar Padrões", style="TButton", command=self.restore_default_parameters)
        restore_p_btn.pack(fill=tk.X, padx=10, pady=(0, 10))

        # 4. Simulation Statistics Frame
        self.stats_frame = ttk.LabelFrame(self.right_panel, text=" Estatísticas da População ", style="TLabelframe")
        self.stats_frame.pack(fill=tk.X, padx=15, pady=5)
        
        self.pop_frames = []
        self.pop_labels = []
        for sp in range(6):  # Support up to 6 species
            sf = tk.Frame(self.stats_frame, bg="#181825")
            sf.pack(fill=tk.X, padx=10, pady=2)
            
            color_indicator = tk.Label(sf, text="  ", bg=SPECIES_COLORS[sp], width=2)
            color_indicator.pack(side=tk.LEFT, padx=(0, 5))
            
            lbl = tk.Label(
                sf, 
                text=f"{SPECIES_NAMES[sp]}: 0", 
                fg=SPECIES_COLORS[sp], 
                bg="#181825", 
                font=("Consolas", 10, "bold")
            )
            lbl.pack(side=tk.LEFT)
            self.pop_frames.append(sf)
            self.pop_labels.append(lbl)
            
        self.summary_lbl = tk.Label(
            self.stats_frame, 
            text="Total: 0 | Ticks: 0 | FPS: 0", 
            font=("Segoe UI", 9, "bold"), 
            bg="#181825", 
            fg="#cdd6f4"
        )
        self.summary_lbl.pack(padx=10, pady=(10, 5), anchor="w")
        
        # 5. Mini Chart Canvas
        chart_lbl = tk.Label(
            self.right_panel, 
            text="Histórico da População (Últimos 150 registros)", 
            font=("Segoe UI", 9, "bold"), 
            bg="#181825", 
            fg="#a6adc8"
        )
        chart_lbl.pack(fill=tk.X, padx=15, pady=(10, 2))
        
        self.chart_canvas = tk.Canvas(
            self.right_panel, 
            width=300, 
            height=130, 
            bg="#11111b", 
            bd=1, 
            highlightbackground="#45475a"
        )
        self.chart_canvas.pack(padx=15, pady=(0, 15))
        
        # 6. Headless Fast Simulator
        headless_frame = ttk.LabelFrame(self.right_panel, text=" Simulação Headless (Rápida) ", style="TLabelframe")
        headless_frame.pack(fill=tk.X, padx=15, pady=5)
        
        hl_input_frame = tk.Frame(headless_frame, bg="#181825")
        hl_input_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(hl_input_frame, text="Ticks:", bg="#181825", fg="#cdd6f4").pack(side=tk.LEFT)
        self.headless_ticks_entry = ttk.Entry(hl_input_frame, width=8)
        self.headless_ticks_entry.pack(side=tk.LEFT, padx=5)
        self.headless_ticks_entry.insert(0, "1000")
        
        self.run_headless_btn = ttk.Button(
            headless_frame, 
            text="Simular Headless", 
            command=self.run_headless_mode
        )
        self.run_headless_btn.pack(fill=tk.X, padx=10, pady=5)
        
        # Initial statistics update
        self.update_stats_display()

    def create_slider(self, parent, label_text, min_val, max_val, default_val, command_func, is_int=False):
        sf = tk.Frame(parent, bg="#181825")
        sf.pack(fill=tk.X, padx=10, pady=4)
        
        lbl_title = tk.Label(sf, text=label_text, font=("Segoe UI", 9), bg="#181825", fg="#bac2de")
        lbl_title.pack(side=tk.LEFT)
        
        val_var = tk.StringVar(value=f"{default_val}")
        entry = ttk.Entry(sf, textvariable=val_var, width=8, font=("Consolas", 9, "bold"), justify=tk.RIGHT)
        entry.pack(side=tk.RIGHT)
        
        updating = False
        
        def on_scale_change(val):
            nonlocal updating
            if updating:
                return
            updating = True
            val_f = float(val)
            if is_int:
                val_f = int(val_f)
                val_var.set(f"{val_f}")
            else:
                val_var.set(f"{val_f:.2f}")
            command_func(val_f)
            updating = False

        scale = tk.Scale(
            parent, 
            from_=min_val, 
            to=max_val, 
            orient=tk.HORIZONTAL, 
            resolution=1 if is_int else 0.01,
            showvalue=False,
            bg="#313244",
            troughcolor="#11111b",
            highlightthickness=0,
            activebackground="#f5c2e7",
            command=on_scale_change
        )
        scale.set(default_val)
        scale.pack(fill=tk.X, padx=10, pady=(0, 6))

        def on_entry_submit(event=None):
            nonlocal updating
            if updating:
                return
            try:
                val_str = val_var.get().strip()
                val_f = float(val_str)
                val_f = max(min_val, min(max_val, val_f))
                if is_int:
                    val_f = int(val_f)
                    val_var.set(f"{val_f}")
                else:
                    val_var.set(f"{val_f:.2f}")
                
                updating = True
                scale.set(val_f)
                command_func(val_f)
                updating = False
            except ValueError:
                if is_int:
                    val_var.set(f"{int(scale.get())}")
                else:
                    val_var.set(f"{scale.get():.2f}")

        entry.bind("<Return>", on_entry_submit)
        entry.bind("<FocusOut>", on_entry_submit)

        return scale

    def auto_save_scenario(self):
        try:
            import os
            os.makedirs("Pesos", exist_ok=True)
            self.sim.save_scenario(os.path.join("Pesos", "config_auto.json"))
        except Exception:
            pass

    def load_auto_scenario_on_startup(self):
        import os
        auto_path = os.path.join("Pesos", "config_auto.json")
        user_def_path = os.path.join("Pesos", "config_padrao_usuario.json")
        target_path = None
        if os.path.exists(auto_path):
            target_path = auto_path
        elif os.path.exists(user_def_path):
            target_path = user_def_path
            
        if target_path:
            success, msg = self.sim.load_scenario(target_path)
            if success:
                self.next_num_species = self.sim.num_species
                self.next_pop_size = getattr(self.sim, "default_pop_size", DEFAULT_POP_SIZE)
                self.next_map_size = self.sim.map_size
                self.sync_gui_from_simulation()

    def sync_gui_from_simulation(self):
        if hasattr(self, "num_species_scale"): self.num_species_scale.set(self.sim.num_species)
        if hasattr(self, "pop_size_scale"): self.pop_size_scale.set(getattr(self.sim, "default_pop_size", DEFAULT_POP_SIZE))
        if hasattr(self, "map_size_scale"): self.map_size_scale.set(self.sim.map_size)
        if hasattr(self, "food_count_scale"): self.food_count_scale.set(self.sim.food_count)
        if hasattr(self, "food_energy_scale"): self.food_energy_scale.set(self.sim.food_energy)
        if hasattr(self, "kill_reward_scale"): self.kill_reward_scale.set(self.sim.kill_reward)
        if hasattr(self, "attack_rad_scale"): self.attack_rad_scale.set(self.sim.attack_radius)
        if hasattr(self, "mutation_scale"): self.mutation_scale.set(self.sim.mutation_rate)
        if hasattr(self, "n_detect_scale"): self.n_detect_scale.set(self.sim.n_detect)
        if hasattr(self, "metabolism_scale"): self.metabolism_scale.set(self.sim.base_metabolic_cost)
        if hasattr(self, "reproduce_threshold_scale"): self.reproduce_threshold_scale.set(self.sim.reproduce_threshold)
        if hasattr(self, "reproduce_cost_scale"): self.reproduce_cost_scale.set(self.sim.reproduce_cost)
        if hasattr(self, "reintroduce_size_scale"): self.reintroduce_size_scale.set(self.sim.reintroduce_size)
        if hasattr(self, "max_pop_threshold_scale"): self.max_pop_threshold_scale.set(self.sim.max_pop_threshold)
        if hasattr(self, "keep_percentage_scale"): self.keep_percentage_scale.set(self.sim.keep_percentage)

        if hasattr(self, "combat_enabled_var"): self.combat_enabled_var.set(self.sim.combat_enabled)
        if hasattr(self, "save_on_extinction_var"): self.save_on_extinction_var.set(self.sim.save_on_extinction)
        if hasattr(self, "auto_reintroduce_var"): self.auto_reintroduce_var.set(self.sim.auto_reintroduce)
        if hasattr(self, "population_control_enabled_var"): self.population_control_enabled_var.set(self.sim.population_control_enabled)

        if hasattr(self, "diet_vars"):
            for sp in range(6):
                if sp in self.diet_vars:
                    self.diet_vars[sp].set(bool(self.sim.can_eat_map_food[sp]))
        if hasattr(self, "predation_grid_vars"):
            for r in range(6):
                for c in range(6):
                    if (r, c) in self.predation_grid_vars:
                        self.predation_grid_vars[(r, c)].set(bool(self.sim.predation_matrix[r, c]))
        if hasattr(self, "reward_entries"):
            for r in range(6):
                for c in range(6):
                    if (r, c) in self.reward_entries:
                        self.reward_entries[(r, c)].set(f"{self.sim.kill_reward_matrix[r, c]:.1f}")

        self.update_model_species_combo()
        self.update_architecture_display()
        self.draw_simulation()
        self.update_stats_display()
        self.draw_chart()

    def save_scenario_dialog(self):
        from tkinter import filedialog
        filepath = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON Scenario", "*.json")],
            title="Salvar Cenário Completo"
        )
        if filepath:
            success, msg = self.sim.save_scenario(filepath)
            if success:
                self.auto_save_scenario()
                messagebox.showinfo("Sucesso", msg)
            else:
                messagebox.showerror("Erro", msg)

    def load_scenario_dialog(self):
        from tkinter import filedialog
        filepath = filedialog.askopenfilename(
            filetypes=[("JSON Scenario", "*.json")],
            title="Carregar Cenário Completo"
        )
        if filepath:
            success, msg = self.sim.load_scenario(filepath)
            if success:
                self.next_num_species = self.sim.num_species
                self.next_pop_size = getattr(self.sim, "default_pop_size", DEFAULT_POP_SIZE)
                self.next_map_size = self.sim.map_size
                self.sync_gui_from_simulation()
                self.auto_save_scenario()
                messagebox.showinfo("Sucesso", msg)
            else:
                messagebox.showerror("Erro", msg)

    def set_user_default_scenario(self):
        import os
        os.makedirs("Pesos", exist_ok=True)
        default_path = os.path.join("Pesos", "config_padrao_usuario.json")
        success, msg = self.sim.save_scenario(default_path)
        if success:
            messagebox.showinfo("Sucesso", "Cenário atual definido como Padrão do Usuário!")
        else:
            messagebox.showerror("Erro", msg)

    def factory_reset_scenario(self):
        import os
        confirm = messagebox.askyesno(
            "Confirmar",
            "Deseja realmente restaurar as configurações, dietas e arquiteturas para os padrões originais de fábrica?"
        )
        if confirm:
            auto_path = os.path.join("Pesos", "config_auto.json")
            if os.path.exists(auto_path):
                try: os.remove(auto_path)
                except Exception: pass
                
            self.sim = Simulation()
            self.next_num_species = self.sim.num_species
            self.next_pop_size = getattr(self.sim, "default_pop_size", DEFAULT_POP_SIZE)
            self.next_map_size = self.sim.map_size
            self.sync_gui_from_simulation()
            messagebox.showinfo("Sucesso", "Configurações restauradas para os padrões de fábrica!")

    # Slider event callbacks
    def change_speed(self, val):
        self.sim_speed = int(val)
        
    def change_food_count(self, val):
        self.sim.food_count = int(val)
        self.auto_save_scenario()
        
    def change_food_energy(self, val):
        self.sim.food_energy = float(val)
        self.auto_save_scenario()
        
    def change_kill_reward(self, val):
        self.sim.kill_reward = float(val)
        self.auto_save_scenario()
        
    def change_attack_radius(self, val):
        self.sim.attack_radius = float(val)
        self.auto_save_scenario()
        
    def change_mutation_rate(self, val):
        self.sim.mutation_rate = float(val)
        self.auto_save_scenario()
        
    def change_n_detect(self, val):
        # Neural weights input size is fixed at max, but we update how many allies are queried
        self.sim.n_detect = int(val)
        self.auto_save_scenario()
        
    def change_metabolism(self, val):
        self.sim.base_metabolic_cost = float(val)
        self.auto_save_scenario()

    def change_reproduce_threshold(self, val):
        self.sim.reproduce_threshold = float(val)
        self.auto_save_scenario()
        
    def change_reproduce_cost(self, val):
        self.sim.reproduce_cost = float(val)
        self.auto_save_scenario()
        
    def change_combat_enabled(self):
        self.sim.combat_enabled = self.combat_enabled_var.get()
        self.auto_save_scenario()

    def change_save_on_extinction(self):
        self.sim.save_on_extinction = self.save_on_extinction_var.get()
        self.auto_save_scenario()

    def change_auto_reintroduce(self):
        self.sim.auto_reintroduce = self.auto_reintroduce_var.get()
        self.auto_save_scenario()

    def change_reintroduce_size(self, val):
        self.sim.reintroduce_size = int(val)
        self.auto_save_scenario()

    def change_population_control_enabled(self):
        self.sim.population_control_enabled = self.population_control_enabled_var.get()
        self.auto_save_scenario()

    def change_max_pop_threshold(self, val):
        self.sim.max_pop_threshold = int(val)
        self.auto_save_scenario()

    def change_keep_percentage(self, val):
        self.sim.keep_percentage = float(val)
        self.auto_save_scenario()

    def change_init_species(self, val):
        self.next_num_species = int(val)
        self.auto_save_scenario()
        
    def change_init_pop_size(self, val):
        self.next_pop_size = int(val)
        self.auto_save_scenario()
        
    def change_init_map_size(self, val):
        self.next_map_size = int(val)
        self.auto_save_scenario()

    def toggle_play(self):
        self.is_running = not self.is_running
        if self.is_running:
            self.play_btn.configure(text="Pausar", style="TButton")
        else:
            self.play_btn.configure(text="Iniciar", style="Play.TButton")

    def step_one_frame(self):
        if not self.is_running:
            self.sim.step()
            self.draw_simulation()
            self.update_stats_display()

    def reset_sim(self):
        self.sim.num_species = self.next_num_species
        self.sim.map_size = self.next_map_size
        self.canvas.configure(width=self.sim.map_size, height=self.sim.map_size)
        self.sim.reset_population(pop_size=self.next_pop_size, preserve_weights=True)
        self.update_model_species_combo()
        self.draw_simulation()
        self.update_stats_display()
        self.draw_chart()
        self.auto_save_scenario()

    def update_model_species_combo(self):
        active_names = [SPECIES_NAMES[i] for i in range(self.sim.num_species)]
        self.model_species_combo['values'] = active_names
        self.arch_species_combo['values'] = active_names
        
        current = self.model_species_var.get()
        if current not in active_names and len(active_names) > 0:
            self.model_species_combo.set(active_names[0])
            self.on_model_species_change(None)
            
        current_arch = self.arch_species_var.get()
        if current_arch not in active_names and len(active_names) > 0:
            self.arch_species_combo.set(active_names[0])
            self.on_arch_species_change(None)

    def on_model_species_change(self, event):
        self.update_architecture_display()

    def update_architecture_display(self):
        sp_name = self.model_species_var.get()
        if sp_name in SPECIES_NAMES:
            sp = SPECIES_NAMES.index(sp_name)
            
            inputs = self.sim.enabled_inputs.get(sp, [])
            hidden = self.sim.hidden_layers_config.get(sp, [])
            
            # Translate inputs to Portuguese labels for readability
            sensor_map = {
                "allies": "Aliados",
                "enemy": "Inimigos",
                "food": "Comida",
                "energy": "Energia",
                "borders": "Bordas",
                "velocity": "Velocidades",
                "memory": "Memória",
                "prey": "Presas (Cadeia)",
                "predator": "Predadores (Cadeia)"
            }
            inputs_translated = [sensor_map.get(name, name) for name in inputs]
            inputs_str = ", ".join(inputs_translated)
            if not inputs_str:
                inputs_str = "Nenhum"
                
            hidden_str = str(hidden) if len(hidden) > 0 else "Linear (Nenhuma)"
            
            I = self.sim.get_input_size(sp)
            O = self.sim.get_output_size(sp)
            shape_str = f"Entrada ({I}) -> Ocultas {hidden} -> Saída ({O})"
            
            self.arch_lbl_inputs.configure(text=f"Entradas: {inputs_str}")
            self.arch_lbl_layers.configure(text=f"Camadas Ocultas: {hidden_str}")
            self.arch_lbl_shape.configure(text=f"Formato Rede: {shape_str}")

    def save_weights_dialog(self):
        from tkinter import filedialog
        sp_name = self.model_species_var.get()
        if sp_name not in SPECIES_NAMES:
            return
        sp = SPECIES_NAMES.index(sp_name)
        
        filepath = filedialog.asksaveasfilename(
            defaultextension=".npz",
            filetypes=[("NumPy Zip", "*.npz")],
            title=f"Salvar Pesos de {sp_name}"
        )
        if filepath:
            success, msg = self.sim.save_species_weights(sp, filepath)
            if success:
                messagebox.showinfo("Sucesso", msg)
            else:
                messagebox.showerror("Erro", msg)
                
    def load_weights_dialog(self):
        from tkinter import filedialog
        sp_name = self.model_species_var.get()
        if sp_name not in SPECIES_NAMES:
            return
        sp = SPECIES_NAMES.index(sp_name)
        
        filepath = filedialog.askopenfilename(
            filetypes=[("NumPy Zip", "*.npz")],
            title=f"Carregar Pesos para {sp_name}"
        )
        if filepath:
            success, msg = self.sim.load_species_weights(sp, filepath)
            if success:
                self.update_architecture_display()
                self.draw_simulation()
                self.update_stats_display()
                self.auto_save_scenario()
                messagebox.showinfo("Sucesso", msg)
            else:
                messagebox.showerror("Erro", msg)

    def reset_weights_dialog(self):
        sp_name = self.model_species_var.get()
        if sp_name not in SPECIES_NAMES:
            return
        sp = SPECIES_NAMES.index(sp_name)
        
        confirm = messagebox.askyesno(
            "Confirmar",
            f"Deseja realmente reiniciar os pesos da espécie {sp_name} para valores aleatórios?"
        )
        if confirm:
            success, msg = self.sim.reset_species_weights(sp)
            if success:
                self.auto_save_scenario()
                messagebox.showinfo("Sucesso", msg)
            else:
                messagebox.showerror("Erro", msg)

    def restore_default_parameters(self):
        # Reset slider values in GUI
        self.food_count_scale.set(120)
        self.food_energy_scale.set(10.0)
        self.kill_reward_scale.set(80.0)
        self.attack_rad_scale.set(15.0)
        self.mutation_scale.set(0.1)
        self.n_detect_scale.set(3)
        self.metabolism_scale.set(0.05)
        self.reproduce_threshold_scale.set(180.0)
        self.reproduce_cost_scale.set(20.0)
        self.reintroduce_size_scale.set(DEFAULT_POP_SIZE)
        self.max_pop_threshold_scale.set(100)
        self.keep_percentage_scale.set(20.0)
        
        # Apply changes to simulation object
        self.sim.food_count = 120
        self.sim.update_food_count()
        self.sim.food_energy = 10.0
        self.sim.kill_reward = 80.0
        self.sim.attack_radius = 15.0
        self.sim.mutation_rate = 0.1
        self.sim.n_detect = 3
        self.sim.base_metabolic_cost = 0.05
        self.sim.reproduce_threshold = 180.0
        self.sim.reproduce_cost = 20.0
        self.sim.combat_enabled = True
        self.combat_enabled_var.set(True)
        
        self.sim.save_on_extinction = False
        self.save_on_extinction_var.set(False)
        self.sim.auto_reintroduce = False
        self.auto_reintroduce_var.set(False)
        self.sim.reintroduce_size = DEFAULT_POP_SIZE
        
        self.sim.population_control_enabled = False
        self.population_control_enabled_var.set(False)
        self.sim.max_pop_threshold = 100
        self.sim.keep_percentage = 20.0
        
        # Reset Dieta e Cadeia Alimentar
        self.sim.can_eat_map_food = [True] * 6
        self.sim.predation_matrix = np.ones((6, 6), dtype=bool)
        np.fill_diagonal(self.sim.predation_matrix, False)
        self.sim.kill_reward_matrix = np.full((6, 6), 80.0, dtype=np.float32)
        if hasattr(self, "set_preset_all_hunt_all"):
            self.set_preset_all_hunt_all()
        
        self.auto_save_scenario()
        messagebox.showinfo("Sucesso", "Parâmetros restaurados para os valores padrão!")

    def setup_architecture_tab(self):
        # Setup modern labelframe and controls inside self.arch_tab
        editor_pane = ttk.Panedwindow(self.arch_tab, orient=tk.HORIZONTAL)
        editor_pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left Panel: Configure parameters
        left_frame = ttk.LabelFrame(editor_pane, text=" Configurar Sensores & Camadas ", style="TLabelframe")
        editor_pane.add(left_frame, weight=1)
        
        # Select target species
        tk.Label(left_frame, text="Configurar para Espécie:", bg="#181825", fg="#bac2de").pack(anchor="w", padx=15, pady=(10, 2))
        self.arch_species_var = tk.StringVar()
        self.arch_species_combo = ttk.Combobox(left_frame, textvariable=self.arch_species_var, state="readonly")
        self.arch_species_combo.pack(fill=tk.X, padx=15, pady=2)
        self.arch_species_combo.bind("<<ComboboxSelected>>", self.on_arch_species_change)
        
        # Checkboxes for sensor selection
        tk.Label(left_frame, text="Sensores de Entrada (Inputs):", bg="#181825", fg="#bac2de").pack(anchor="w", padx=15, pady=(15, 2))
        
        self.sensor_vars = {}
        sensors = [
            ("allies", "Vizinhos Aliados (Distância e Ângulo)"),
            ("enemy", "Inimigo Mais Próximo (Distância e Ângulo)"),
            ("food", "Comida Mais Próxima (Distância e Ângulo)"),
            ("energy", "Energia Atual (Nível Normalizado)"),
            ("borders", "Proximidade com as Bordas (Paredes)"),
            ("velocity", "Vetor Velocidade dos Vizinhos"),
            ("memory", "Memória Interna Recorrente (Estado Interno)"),
            ("prey", "Presas Vivas (Distância e Ângulo) - Cadeia Alimentar"),
            ("predator", "Predadores Vivos (Distância e Ângulo) - Cadeia Alimentar")
        ]
        
        for name, label in sensors:
            var = tk.BooleanVar(value=True)
            self.sensor_vars[name] = var
            cb = tk.Checkbutton(
                left_frame, text=label, variable=var,
                bg="#181825", fg="#cdd6f4", selectcolor="#313244",
                activebackground="#181825", activeforeground="#f5c2e7"
            )
            cb.pack(anchor="w", padx=25, pady=3)
            
        # Hidden layers list
        tk.Label(left_frame, text="Camadas Ocultas (Ex: 16, 8 para duas camadas ocultas, ou 32, 16, 8, 4 para 4 camadas):", bg="#181825", fg="#bac2de").pack(anchor="w", padx=15, pady=(15, 2))
        self.hidden_layers_entry = ttk.Entry(left_frame)
        self.hidden_layers_entry.pack(fill=tk.X, padx=15, pady=2)
        self.hidden_layers_entry.insert(0, "8")
        
        # Depth Preset Buttons
        depth_preset_frame = tk.Frame(left_frame, bg="#181825")
        depth_preset_frame.pack(fill=tk.X, padx=15, pady=5)
        
        def set_layers(str_val):
            self.hidden_layers_entry.delete(0, tk.END)
            self.hidden_layers_entry.insert(0, str_val)
            
        p1 = ttk.Button(depth_preset_frame, text="Rasa [8]", command=lambda: set_layers("8"))
        p1.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        p2 = ttk.Button(depth_preset_frame, text="Média [16, 8]", command=lambda: set_layers("16, 8"))
        p2.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        p3 = ttk.Button(depth_preset_frame, text="Profunda [32, 16, 8]", command=lambda: set_layers("32, 16, 8"))
        p3.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        p4 = ttk.Button(depth_preset_frame, text="Ultra [32, 24, 16, 8]", command=lambda: set_layers("32, 24, 16, 8"))
        p4.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        
        # Right Panel: Templates & Actions
        right_frame = ttk.LabelFrame(editor_pane, text=" Templates & Ações ", style="TLabelframe")
        editor_pane.add(right_frame, weight=1)
        
        # Apply button
        apply_btn = ttk.Button(right_frame, text="Aplicar Arquitetura (Próximo Reset)", command=self.apply_architecture_template)
        apply_btn.pack(fill=tk.X, padx=15, pady=15)
        
        # Reset current weights button
        reset_arch_btn = ttk.Button(right_frame, text="Reiniciar Pesos (Com esta Estrutura)", style="Danger.TButton", command=self.apply_and_reinitialize_weights)
        reset_arch_btn.pack(fill=tk.X, padx=15, pady=10)
        
        # Spacer
        tk.Label(right_frame, text="", bg="#181825").pack(pady=20)
        
        # Save template JSON button
        save_t_btn = ttk.Button(right_frame, text="Salvar Template JSON", command=self.save_template_dialog)
        save_t_btn.pack(fill=tk.X, padx=15, pady=10)
        
        # Load template JSON button
        load_t_btn = ttk.Button(right_frame, text="Carregar Template JSON", command=self.load_template_dialog)
        load_t_btn.pack(fill=tk.X, padx=15, pady=10)
        
        # Info label
        info_text = (
            "Como Usar:\n"
            "1. Escolha a espécie que deseja configurar.\n"
            "2. Escolha os sensores de entrada e digite a estrutura de camadas ocultas (qualquer profundidade).\n"
            "3. Clique em 'Aplicar Arquitetura' para salvar as preferências.\n"
            "   (Isso terá efeito no próximo Reset da simulação).\n"
            "4. Ou clique em 'Reiniciar Pesos' para recriar a população da espécie\n"
            "   com a nova estrutura imediatamente!"
        )
        info_lbl = tk.Label(right_frame, text=info_text, justify=tk.LEFT, bg="#181825", fg="#a6adc8")
        info_lbl.pack(fill=tk.X, padx=15, pady=20)

    def setup_food_web_tab(self):
        # Master scrollable pane inside food_web_tab
        fw_scroll_canvas = tk.Canvas(self.food_web_tab, bg="#181825", bd=0, highlightthickness=0)
        fw_scrollbar = ttk.Scrollbar(self.food_web_tab, orient="vertical", command=fw_scroll_canvas.yview)
        
        fw_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        fw_scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        fw_panel = ttk.Frame(fw_scroll_canvas, style="TFrame")
        fw_panel.bind(
            "<Configure>",
            lambda e: fw_scroll_canvas.configure(scrollregion=fw_scroll_canvas.bbox("all"))
        )
        
        canvas_win = fw_scroll_canvas.create_window((0, 0), window=fw_panel, anchor="nw")
        fw_scroll_canvas.configure(yscrollcommand=fw_scrollbar.set)
        
        fw_scroll_canvas.bind("<Configure>", lambda e: fw_scroll_canvas.itemconfig(canvas_win, width=e.width))

        # --- Section 1: Dieta das Espécies (Comida do Mapa) ---
        diet_frame = ttk.LabelFrame(fw_panel, text=" Dieta das Espécies (Comida do Mapa) ", style="TLabelframe")
        diet_frame.pack(fill=tk.X, padx=15, pady=10)
        
        tk.Label(
            diet_frame, 
            text="Marque quais espécies têm capacidade de se alimentar das sementes/plantas que surgem no mapa.\n"
                 "Espécies desmarcadas são Carnívoras Obrigatórias (vivem exclusivamente da energia de caça):",
            bg="#181825", fg="#a6adc8", justify=tk.LEFT
        ).pack(anchor="w", padx=15, pady=5)
        
        self.diet_vars = {}
        diet_grid_frame = tk.Frame(diet_frame, bg="#181825")
        diet_grid_frame.pack(fill=tk.X, padx=15, pady=5)
        
        for sp in range(6):
            var = tk.BooleanVar(value=self.sim.can_eat_map_food[sp])
            self.diet_vars[sp] = var
            
            def make_cmd(s=sp, v=var):
                return lambda: self.on_diet_change(s, v.get())
                
            chk = tk.Checkbutton(
                diet_grid_frame,
                text=f"{SPECIES_NAMES[sp]}",
                variable=var,
                command=make_cmd(sp, var),
                bg="#181825", fg=SPECIES_COLORS[sp], selectcolor="#313244",
                activebackground="#181825", activeforeground="#f5c2e7",
                font=("Segoe UI", 10, "bold")
            )
            chk.grid(row=sp//3, column=sp%3, sticky="w", padx=15, pady=5)

        # --- Section 2: Matriz da Cadeia Alimentar (Predador -> Presa) ---
        web_frame = ttk.LabelFrame(fw_panel, text=" Matriz da Cadeia Alimentar (Relações Predador -> Presa) ", style="TLabelframe")
        web_frame.pack(fill=tk.X, padx=15, pady=10)
        
        tk.Label(
            web_frame, 
            text="Defina o gráfico de predação direcionada. Linhas = Predador (Atacante) | Colunas = Presa (Alvo):\n"
                 "(Exemplo: Se linha Ignis e coluna Aqua estiver marcada, Ignis pode se alimentar de Aqua).",
            bg="#181825", fg="#a6adc8", justify=tk.LEFT
        ).pack(anchor="w", padx=15, pady=5)
        
        matrix_grid_frame = tk.Frame(web_frame, bg="#181825")
        matrix_grid_frame.pack(padx=15, pady=10)
        
        # Column headers (Preys)
        tk.Label(matrix_grid_frame, text="Predador \\ Presa", bg="#181825", fg="#f5c2e7", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, padx=5, pady=5)
        for col_sp in range(6):
            lbl = tk.Label(matrix_grid_frame, text=SPECIES_NAMES[col_sp][:4], bg="#181825", fg=SPECIES_COLORS[col_sp], font=("Segoe UI", 9, "bold"))
            lbl.grid(row=0, column=col_sp+1, padx=5, pady=5)
            
        self.predation_grid_vars = {}
        for row_sp in range(6):
            # Row header (Predator)
            row_lbl = tk.Label(matrix_grid_frame, text=SPECIES_NAMES[row_sp], bg="#181825", fg=SPECIES_COLORS[row_sp], font=("Segoe UI", 9, "bold"))
            row_lbl.grid(row=row_sp+1, column=0, sticky="e", padx=5, pady=3)
            
            for col_sp in range(6):
                var = tk.BooleanVar(value=bool(self.sim.predation_matrix[row_sp, col_sp]))
                self.predation_grid_vars[(row_sp, col_sp)] = var
                
                def make_matrix_cmd(r=row_sp, c=col_sp, v=var):
                    return lambda: self.on_predation_matrix_change(r, c, v.get())
                    
                chk = tk.Checkbutton(
                    matrix_grid_frame,
                    variable=var,
                    command=make_matrix_cmd(row_sp, col_sp, var),
                    bg="#181825", selectcolor="#313244", activebackground="#181825"
                )
                chk.grid(row=row_sp+1, column=col_sp+1, padx=5, pady=3)

        # Preset Buttons for Food Web
        preset_frame = tk.Frame(web_frame, bg="#181825")
        preset_frame.pack(fill=tk.X, padx=15, pady=5)
        
        b1 = ttk.Button(preset_frame, text="Todos caçam Todos", command=self.set_preset_all_hunt_all)
        b1.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        b2 = ttk.Button(preset_frame, text="Cadeia Linear", command=self.set_preset_linear_chain)
        b2.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        b3 = ttk.Button(preset_frame, text="Herbívoros vs Carnívoros", command=self.set_preset_herbivore_carnivore)
        b3.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        # --- Section 3: Recompensa Energética por Abate (Predador -> Presa) ---
        reward_frame = ttk.LabelFrame(fw_panel, text=" Recompensa Energética Customizada por Abate ", style="TLabelframe")
        reward_frame.pack(fill=tk.X, padx=15, pady=10)
        
        tk.Label(
            reward_frame,
            text="Defina quanta energia cada predador ganha ao abater uma presa de cada espécie:",
            bg="#181825", fg="#a6adc8", justify=tk.LEFT
        ).pack(anchor="w", padx=15, pady=5)
        
        reward_grid_frame = tk.Frame(reward_frame, bg="#181825")
        reward_grid_frame.pack(padx=15, pady=10)
        
        tk.Label(reward_grid_frame, text="Predador \\ Presa", bg="#181825", fg="#f5c2e7", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, padx=5, pady=5)
        for col_sp in range(6):
            lbl = tk.Label(reward_grid_frame, text=SPECIES_NAMES[col_sp][:4], bg="#181825", fg=SPECIES_COLORS[col_sp], font=("Segoe UI", 9, "bold"))
            lbl.grid(row=0, column=col_sp+1, padx=5, pady=5)
            
        self.reward_entries = {}
        for row_sp in range(6):
            row_lbl = tk.Label(reward_grid_frame, text=SPECIES_NAMES[row_sp], bg="#181825", fg=SPECIES_COLORS[row_sp], font=("Segoe UI", 9, "bold"))
            row_lbl.grid(row=row_sp+1, column=0, sticky="e", padx=5, pady=3)
            
            for col_sp in range(6):
                val_var = tk.StringVar(value=f"{self.sim.kill_reward_matrix[row_sp, col_sp]:.1f}")
                entry = ttk.Entry(reward_grid_frame, textvariable=val_var, width=6, font=("Consolas", 8), justify=tk.RIGHT)
                entry.grid(row=row_sp+1, column=col_sp+1, padx=3, pady=3)
                self.reward_entries[(row_sp, col_sp)] = val_var
                
                def make_reward_cmd(r=row_sp, c=col_sp, v=val_var):
                    def _update(event=None):
                        try:
                            val = float(v.get())
                            self.sim.kill_reward_matrix[r, c] = val
                        except ValueError:
                            pass
                    return _update
                    
                entry.bind("<Return>", make_reward_cmd(row_sp, col_sp, val_var))
                entry.bind("<FocusOut>", make_reward_cmd(row_sp, col_sp, val_var))

        apply_rewards_btn = ttk.Button(reward_frame, text="Aplicar Todas as Recompensas", command=self.apply_kill_rewards_from_entries)
        apply_rewards_btn.pack(fill=tk.X, padx=15, pady=10)

    def on_diet_change(self, sp, can_eat):
        self.sim.can_eat_map_food[sp] = can_eat
        self.auto_save_scenario()

    def on_predation_matrix_change(self, predator_sp, prey_sp, is_active):
        self.sim.predation_matrix[predator_sp, prey_sp] = is_active
        self.auto_save_scenario()

    def set_preset_all_hunt_all(self):
        for r in range(6):
            for c in range(6):
                val = (r != c)
                self.sim.predation_matrix[r, c] = val
                if (r, c) in self.predation_grid_vars:
                    self.predation_grid_vars[(r, c)].set(val)
        self.auto_save_scenario()

    def set_preset_linear_chain(self):
        self.sim.predation_matrix.fill(False)
        for r in range(6):
            next_sp = (r + 1) % 6
            self.sim.predation_matrix[r, next_sp] = True
        for (r, c), var in self.predation_grid_vars.items():
            var.set(bool(self.sim.predation_matrix[r, c]))
        self.auto_save_scenario()

    def set_preset_herbivore_carnivore(self):
        for sp in range(6):
            can_eat = (sp < 3)
            self.sim.can_eat_map_food[sp] = can_eat
            if sp in self.diet_vars:
                self.diet_vars[sp].set(can_eat)
                
        self.sim.predation_matrix.fill(False)
        for predator in [3, 4, 5]:
            for prey in [0, 1, 2]:
                self.sim.predation_matrix[predator, prey] = True
                
        for (r, c), var in self.predation_grid_vars.items():
            var.set(bool(self.sim.predation_matrix[r, c]))
        self.auto_save_scenario()

    def apply_kill_rewards_from_entries(self):
        for (r, c), var in self.reward_entries.items():
            try:
                val = float(var.get())
                self.sim.kill_reward_matrix[r, c] = val
            except ValueError:
                pass
        self.auto_save_scenario()
        messagebox.showinfo("Sucesso", "Recompensas energéticas de combate salvas com sucesso!")

    def on_arch_species_change(self, event):
        sp_name = self.arch_species_var.get()
        if sp_name in SPECIES_NAMES:
            sp = SPECIES_NAMES.index(sp_name)
            inputs = self.sim.enabled_inputs[sp]
            for name, var in self.sensor_vars.items():
                var.set(name in inputs)
            hidden_str = ", ".join(map(str, self.sim.hidden_layers_config[sp]))
            self.hidden_layers_entry.delete(0, tk.END)
            self.hidden_layers_entry.insert(0, hidden_str)

    def apply_architecture_template(self):
        sp_name = self.arch_species_var.get()
        if sp_name not in SPECIES_NAMES:
            return
        sp = SPECIES_NAMES.index(sp_name)
        
        active_sensors = []
        for name, var in self.sensor_vars.items():
            if var.get():
                active_sensors.append(name)
                
        if len(active_sensors) == 0:
            messagebox.showerror("Erro", "Você deve selecionar pelo menos um sensor de entrada!")
            return
            
        hidden_str = self.hidden_layers_entry.get().strip()
        hidden_layers = []
        if hidden_str:
            try:
                hidden_layers = [int(x.strip()) for x in hidden_str.split(",") if x.strip()]
            except ValueError:
                messagebox.showerror("Erro", "Formato de camadas ocultas inválido! Use números separados por vírgula.")
                return
                
        self.sim.next_enabled_inputs[sp] = active_sensors
        self.sim.next_hidden_layers_config[sp] = hidden_layers
        self.auto_save_scenario()
        messagebox.showinfo("Sucesso", f"Arquitetura da espécie {sp_name} atualizada! Terá efeito no próximo reset.")

    def apply_and_reinitialize_weights(self):
        sp_name = self.arch_species_var.get()
        if sp_name not in SPECIES_NAMES:
            return
        sp = SPECIES_NAMES.index(sp_name)
        
        active_sensors = []
        for name, var in self.sensor_vars.items():
            if var.get():
                active_sensors.append(name)
                
        if len(active_sensors) == 0:
            messagebox.showerror("Erro", "Você deve selecionar pelo menos um sensor de entrada!")
            return
            
        hidden_str = self.hidden_layers_entry.get().strip()
        hidden_layers = []
        if hidden_str:
            try:
                hidden_layers = [int(x.strip()) for x in hidden_str.split(",") if x.strip()]
            except ValueError:
                messagebox.showerror("Erro", "Formato de camadas ocultas inválido!")
                return
                
        self.sim.enabled_inputs[sp] = active_sensors
        self.sim.hidden_layers_config[sp] = hidden_layers
        self.sim.next_enabled_inputs[sp] = active_sensors
        self.sim.next_hidden_layers_config[sp] = hidden_layers
        
        idx_S = torch.where(self.sim.species == sp)[0]
        num_sp = len(idx_S)
        if num_sp == 0:
            num_sp = getattr(self.sim, "default_pop_size", DEFAULT_POP_SIZE)
            
        if len(idx_S) == 0:
            new_pos = torch.rand(num_sp, 2, device=DEVICE) * (self.sim.map_size - 200) + 100
            new_vel = torch.zeros((num_sp, 2), device=DEVICE, dtype=torch.float32)
            new_heads = torch.rand(num_sp, device=DEVICE) * (2 * np.pi)
            new_species = torch.full((num_sp,), sp, dtype=torch.int32, device=DEVICE)
            new_energy = torch.full((num_sp,), 100.0, dtype=torch.float32, device=DEVICE)
            new_age = torch.zeros(num_sp, dtype=torch.float32, device=DEVICE)
            new_memory = torch.zeros((num_sp, 2), dtype=torch.float32, device=DEVICE)
            
            self.sim.positions = torch.cat([self.sim.positions, new_pos], dim=0)
            self.sim.velocities = torch.cat([self.sim.velocities, new_vel], dim=0)
            self.sim.headings = torch.cat([self.sim.headings, new_heads], dim=0)
            self.sim.species = torch.cat([self.sim.species, new_species], dim=0)
            self.sim.energy = torch.cat([self.sim.energy, new_energy], dim=0)
            self.sim.age = torch.cat([self.sim.age, new_age], dim=0)
            self.sim.memory = torch.cat([self.sim.memory, new_memory], dim=0)
            
            self.sim.init_species_weights(sp, num_sp)
        else:
            self.sim.init_species_weights(sp, num_sp)
            self.sim.age[idx_S] = 0.0
            self.sim.memory[idx_S] = 0.0
            
        self.draw_simulation()
        self.update_stats_display()
        self.auto_save_scenario()
        messagebox.showinfo("Sucesso", f"Pesos da espécie {sp_name} reiniciados imediatamente com a nova estrutura!")

    def save_template_dialog(self):
        import json
        from tkinter import filedialog
        
        active_sensors = []
        for name, var in self.sensor_vars.items():
            if var.get():
                active_sensors.append(name)
                
        hidden_str = self.hidden_layers_entry.get().strip()
        hidden_layers = []
        if hidden_str:
            try:
                hidden_layers = [int(x.strip()) for x in hidden_str.split(",") if x.strip()]
            except ValueError:
                messagebox.showerror("Erro", "Formato de camadas ocultas inválido!")
                return
                
        template = {
            "enabled_inputs": active_sensors,
            "hidden_layers_config": hidden_layers
        }
        
        filepath = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON File", "*.json")],
            title="Salvar Template de Rede Neural"
        )
        if filepath:
            try:
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(template, f, indent=4)
                messagebox.showinfo("Sucesso", "Template de rede neural salvo com sucesso!")
            except Exception as e:
                messagebox.showerror("Erro", f"Erro ao salvar template: {str(e)}")

    def load_template_dialog(self):
        import json
        from tkinter import filedialog
        
        filepath = filedialog.askopenfilename(
            filetypes=[("JSON File", "*.json")],
            title="Carregar Template de Rede Neural"
        )
        if filepath:
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    template = json.load(f)
                    
                enabled_inputs = template.get("enabled_inputs", [])
                hidden_layers = template.get("hidden_layers_config", [])
                
                for name, var in self.sensor_vars.items():
                    var.set(name in enabled_inputs)
                    
                hidden_str = ", ".join(map(str, hidden_layers))
                self.hidden_layers_entry.delete(0, tk.END)
                self.hidden_layers_entry.insert(0, hidden_str)
                
                messagebox.showinfo("Sucesso", "Template de rede neural carregado no editor!")
            except Exception as e:
                messagebox.showerror("Erro", f"Erro ao carregar template: {str(e)}")

    def update_loop(self):
        try:
            if self.is_running:
                start_time = time.time()
                
                # Execute multiple simulation steps per render frame if speed is high
                for _ in range(self.sim_speed):
                    self.sim.step()
                    if len(self.sim.positions) == 0:
                        self.is_running = False
                        self.play_btn.configure(text="Iniciar", style="Play.TButton")
                        messagebox.showinfo("Fim da Simulação", "Toda a população foi extinta!")
                        break
                        
                self.draw_simulation()
                self.update_stats_display()
                
                # Update FPS calculation
                self.frame_count += 1
                now = time.time()
                elapsed = now - self.last_fps_time
                if elapsed >= 1.0:
                    self.current_fps = int(self.frame_count / elapsed)
                    self.frame_count = 0
                    self.last_fps_time = now
                
                # Draw chart every 100 frames
                if self.sim.ticks % 100 == 0:
                    self.draw_chart()
        except Exception as e:
            # Catch any exceptions (tensor dimension mismatch, etc.) to prevent the render loop from dying
            self.is_running = False
            self.play_btn.configure(text="Iniciar", style="Play.TButton")
            messagebox.showerror(
                "Erro na Simulação",
                f"Ocorreu um erro durante o passo da simulação:\n\n{type(e).__name__}: {e}\n\n"
                "A simulação foi pausada. Verifique a arquitetura neural e tente novamente."
            )
        finally:
            # ALWAYS re-schedule to keep the GUI responsive
            self.root.after(16, self.update_loop)

    def draw_simulation(self):
        self.canvas.delete("all")
        
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w <= 1 or canvas_h <= 1:
            canvas_w = MAP_SIZE
            canvas_h = MAP_SIZE
            
        # Draw canvas background matching window bg
        self.canvas.create_rectangle(0, 0, canvas_w, canvas_h, fill="#1e1e2e", outline="")
        
        # Calculate aspect-ratio preserving scaling factors
        scale = min(canvas_w, canvas_h) / self.sim.map_size
        offset_x = (canvas_w - self.sim.map_size * scale) / 2.0
        offset_y = (canvas_h - self.sim.map_size * scale) / 2.0
        
        # Draw aquarium boundaries background
        self.canvas.create_rectangle(
            offset_x, offset_y, 
            offset_x + self.sim.map_size * scale, 
            offset_y + self.sim.map_size * scale, 
            fill="#11111b", outline="#45475a", width=1
        )
        
        # Convert tensors to numpy CPU arrays for Tkinter canvas drawing
        food_pos = self.sim.food_positions.cpu().numpy()
        positions = self.sim.positions.cpu().numpy()
        headings = self.sim.headings.cpu().numpy()
        species = self.sim.species.cpu().numpy()
        energy = self.sim.energy.cpu().numpy()
        
        # 1. Draw food
        for x, y in food_pos:
            cx = offset_x + x * scale
            cy = offset_y + y * scale
            r = 2 * scale
            self.canvas.create_oval(
                cx - r, cy - r, cx + r, cy + r,
                fill="#a6e3a1", outline=""
            )
            
        # 2. Draw combat flashes
        for p, atk_color, vic_color, k in self.sim.combat_events:
            cx = offset_x + p[0] * scale
            cy = offset_y + p[1] * scale
            r_flash = 20.0 * scale
            self.canvas.create_oval(
                cx - r_flash, cy - r_flash, cx + r_flash, cy + r_flash,
                outline=atk_color, width=max(1, int(2 * scale)), dash=(4, 2)
            )
            self.canvas.create_text(
                cx, cy - 15 * scale,
                text=f"x{k} ATK",
                fill=atk_color,
                font=("Consolas", max(6, int(8 * scale)), "bold")
            )
            
        # 3. Draw agents
        for i in range(len(positions)):
            x, y = positions[i]
            head = headings[i]
            sp = species[i]
            eng = energy[i]
            
            color = SPECIES_COLORS[sp]
            
            # Dynamic size based on energy (minimum radius 3.5, maximum 10)
            radius = 3.5 + min(eng, self.sim.max_energy) / 25.0
            
            cx = offset_x + x * scale
            cy = offset_y + y * scale
            cr = radius * scale
            
            # Body circle
            self.canvas.create_oval(
                cx - cr, cy - cr, cx + cr, cy + cr,
                fill=color, outline="#11111b", width=1
            )
            
            # Heading indicator line (nose)
            nose_len = (radius + 4) * scale
            nx = cx + np.cos(head) * nose_len
            ny = cy + np.sin(head) * nose_len
            self.canvas.create_line(
                cx, cy, nx, ny,
                fill="#ffffff", width=max(1, int(1.5 * scale))
            )

    def update_stats_display(self):
        # Update species population labels
        total_alive = 0
        for sp in range(6):
            if sp < self.sim.num_species:
                self.pop_frames[sp].pack(fill=tk.X, padx=10, pady=2)
                count = int(torch.sum(self.sim.species == sp).item())
                total_alive += count
                self.pop_labels[sp].configure(text=f"{SPECIES_NAMES[sp]}: {count}")
            else:
                self.pop_frames[sp].pack_forget()
            
        # Update summary label
        self.summary_lbl.configure(
            text=f"Total Vivo: {total_alive} | Ticks: {self.sim.ticks} | FPS: {self.current_fps}"
        )
        
        # Real-time display of the currently selected species' architecture
        self.update_architecture_display()

    def draw_chart(self):
        self.chart_canvas.delete("all")
        
        # Dimensions
        w = 300
        h = 130
        margin_x = 10
        margin_y = 10
        
        # Grid lines
        self.chart_canvas.create_line(margin_x, margin_y, margin_x, h - margin_y, fill="#45475a")
        self.chart_canvas.create_line(margin_x, h - margin_y, w - margin_x, h - margin_y, fill="#45475a")
        
        # Check if we have history
        ticks = self.sim.history["ticks"]
        if len(ticks) < 2:
            return
            
        # Find maximum population value for scaling
        max_pop = 10
        for sp in range(self.sim.num_species):
            pops = self.sim.history["populations"][sp]
            if len(pops) > 0:
                max_pop = max(max_pop, max(pops))
                
        plot_w = w - 2 * margin_x
        plot_h = h - 2 * margin_y
        
        # Plot lines for each species
        for sp in range(self.sim.num_species):
            pops = self.sim.history["populations"][sp]
            color = SPECIES_COLORS[sp]
            
            # Use the minimum size to prevent IndexError if lists are temporarily out of sync
            num_points = min(len(ticks), len(pops))
            if num_points < 2:
                continue
                
            points = []
            for idx in range(num_points):
                x = margin_x + (idx / (num_points - 1)) * plot_w
                y = (h - margin_y) - (pops[idx] / max_pop) * plot_h
                points.append((x, y))
                
            # Draw line segments
            for idx in range(len(points) - 1):
                x1, y1 = points[idx]
                x2, y2 = points[idx + 1]
                self.chart_canvas.create_line(x1, y1, x2, y2, fill=color, width=2)
                
        # Draw max population indicator text
        self.chart_canvas.create_text(
            margin_x + 5, margin_y + 5,
            text=f"Max: {max_pop}",
            fill="#a6adc8",
            anchor="w",
            font=("Consolas", 8)
        )

    def run_headless_mode(self):
        try:
            num_ticks = int(self.headless_ticks_entry.get())
        except ValueError:
            messagebox.showerror("Erro", "Por favor, digite um número inteiro de ticks válido!")
            return
            
        if num_ticks <= 0:
            messagebox.showerror("Erro", "O número de ticks deve ser maior que zero!")
            return
            
        # Pause real-time loop first
        was_running = self.is_running
        self.is_running = False
        self.play_btn.configure(text="Iniciar", style="Play.TButton")
        
        # Set up a loading / progress window
        progress_win = tk.Toplevel(self.root)
        progress_win.title("Simulando...")
        progress_win.geometry("350x120")
        progress_win.configure(bg="#1e1e2e")
        progress_win.grab_set()  # Modal window
        progress_win.resizable(False, False)
        
        tk.Label(
            progress_win, 
            text=f"Simulando {num_ticks} ticks em alto desempenho...", 
            bg="#1e1e2e", 
            fg="#cdd6f4",
            font=("Segoe UI", 10, "bold")
        ).pack(pady=15)
        
        progress = ttk.Progressbar(progress_win, orient="horizontal", length=280, mode="determinate")
        progress.pack(pady=5)
        
        progress_win.update()
        
        # Run headless simulation block-by-block to allow updating UI progress
        start_time = time.time()
        
        block_size = 100
        completed_ticks = 0
        
        extinct = False
        
        while completed_ticks < num_ticks:
            current_block = min(block_size, num_ticks - completed_ticks)
            for _ in range(current_block):
                self.sim.step()
                if len(self.sim.positions) == 0:
                    extinct = True
                    break
            
            if extinct:
                break
                
            completed_ticks += current_block
            progress["value"] = (completed_ticks / num_ticks) * 100
            progress_win.update()
            
        progress_win.destroy()
        end_time = time.time()
        elapsed = end_time - start_time
        
        # Sync visualization state
        self.draw_simulation()
        self.update_stats_display()
        self.draw_chart()
        
        if extinct:
            messagebox.showinfo(
                "Fim da Simulação (Headless)", 
                f"Toda a população foi extinta após {self.sim.ticks} ticks totais.\nTempo decorrido: {elapsed:.2f} segundos."
            )
        else:
            messagebox.showinfo(
                "Simulação Concluída", 
                f"Simulados {num_ticks} ticks in {elapsed:.4f} segundos.\nVelocidade média: {num_ticks/elapsed:.1f} ticks/segundo.\nPopulação atual: {len(self.sim.positions)} agentes."
            )
            
        if was_running and not extinct:
            self.toggle_play()

if __name__ == "__main__":
    root = tk.Tk()
    app = SimulationGUI(root)
    root.mainloop()
