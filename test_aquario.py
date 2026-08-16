import unittest
import numpy as np
import os
import sys
import torch

# Add workspace path to system path to import
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from aquario_evolutivo import Simulation, MAP_SIZE, DEVICE

class TestAquarioSimulation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.sim = Simulation(map_size=400)
        self.sim.reset_population()

    def test_soa_initialization(self):
        """Test if the Structure of Arrays (SoA) is initialized with correct shapes and types."""
        N = len(self.sim.positions)
        self.assertEqual(self.sim.positions.shape, (N, 2))
        self.assertEqual(self.sim.velocities.shape, (N, 2))
        self.assertEqual(self.sim.headings.shape, (N,))
        self.assertEqual(self.sim.species.shape, (N,))
        self.assertEqual(self.sim.energy.shape, (N,))
        self.assertEqual(self.sim.age.shape, (N,))
        self.assertEqual(self.sim.memory.shape, (N, 2))
        
        # Neural weights shapes and type per species
        for sp in range(self.sim.num_species):
            N_sp = int(torch.sum(self.sim.species == sp).item())
            layers = self.sim.get_layer_sizes(sp)
            self.assertEqual(len(self.sim.weights[sp]), len(layers) - 1)
            for i in range(len(layers) - 1):
                self.assertIsInstance(self.sim.weights[sp][i], torch.Tensor)
                self.assertEqual(self.sim.weights[sp][i].device, DEVICE)
                self.assertEqual(self.sim.weights[sp][i].shape, (N_sp, layers[i], layers[i+1]))
                self.assertEqual(self.sim.biases[sp][i].shape, (N_sp, 1, layers[i+1]))

    def test_kd_tree_ally_search(self):
        """Test if KDTree searches correctly detect nearby allies and output correct shapes."""
        self.sim.positions = torch.tensor([
            [100.0, 100.0],
            [100.0, 105.0],
            [105.0, 100.0]
        ], dtype=torch.float32, device=DEVICE)
        self.sim.headings = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=DEVICE)
        self.sim.velocities = torch.zeros((3, 2), dtype=torch.float32, device=DEVICE)
        self.sim.species = torch.tensor([0, 0, 0], dtype=torch.int32, device=DEVICE)
        self.sim.energy = torch.tensor([100.0, 100.0, 100.0], dtype=torch.float32, device=DEVICE)
        self.sim.age = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        self.sim.memory = torch.zeros((3, 2), dtype=torch.float32, device=DEVICE)
        
        # Set config and init weights
        self.sim.n_detect = 2
        self.sim.enabled_inputs[0] = ["allies", "enemy", "food", "energy"]
        self.sim.hidden_layers_config[0] = [8]
        self.sim.init_species_weights(0, 3)
        
        self.sim.step()
        self.assertEqual(len(self.sim.positions), 3)

    def test_neural_network_vectorized(self):
        """Test if the feedforward operation runs vectorized and outputs valid control ranges."""
        N = 5
        self.sim.positions = torch.rand(N, 2, device=DEVICE) * 300.0 + 50.0
        self.sim.headings = torch.rand(N, device=DEVICE) * (2 * np.pi)
        self.sim.velocities = torch.zeros((N, 2), device=DEVICE, dtype=torch.float32)
        self.sim.species = torch.tensor([0, 1, 2, 3, 0], dtype=torch.int32, device=DEVICE)
        self.sim.energy = torch.full((N,), 100.0, dtype=torch.float32, device=DEVICE)
        self.sim.age = torch.zeros(N, dtype=torch.float32, device=DEVICE)
        self.sim.memory = torch.zeros((N, 2), dtype=torch.float32, device=DEVICE)
        
        # Initialize weight dictionaries for each species in the test
        self.sim.weights = {}
        self.sim.biases = {}
        for sp in range(4):
            self.sim.enabled_inputs[sp] = ["allies", "enemy", "food", "energy"]
            self.sim.hidden_layers_config[sp] = [8]
            N_sp = int(torch.sum(self.sim.species == sp).item())
            self.sim.init_species_weights(sp, N_sp)
        
        self.sim.food_positions = torch.empty((0, 2), dtype=torch.float32, device=DEVICE)
        self.sim.food_count = 0
        self.sim.attack_radius = 0.0
        
        # Run step
        self.sim.step()
        
        # Confirm that positions have changed due to step movement
        self.assertFalse(torch.allclose(self.sim.velocities, torch.zeros_like(self.sim.velocities)))
        # Check energy metabolism decay
        self.assertTrue(torch.all(self.sim.energy < 100.0))

    def test_combat_system(self):
        """Test combat coordination cost splitting, reward distribution, and victim deletion."""
        self.sim.positions = torch.tensor([
            [200.0, 200.0],
            [201.0, 201.0],
            [199.0, 201.0]
        ], dtype=torch.float32, device=DEVICE)
        self.sim.headings = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=DEVICE)
        self.sim.velocities = torch.zeros((3, 2), dtype=torch.float32, device=DEVICE)
        self.sim.species = torch.tensor([0, 1, 1], dtype=torch.int32, device=DEVICE)
        self.sim.energy = torch.tensor([80.0, 50.0, 50.0], dtype=torch.float32, device=DEVICE)
        self.sim.age = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        self.sim.memory = torch.zeros((3, 2), dtype=torch.float32, device=DEVICE)
        
        self.sim.weights = {}
        self.sim.biases = {}
        for sp in [0, 1]:
            self.sim.enabled_inputs[sp] = ["allies", "enemy", "food", "energy"]
            self.sim.hidden_layers_config[sp] = [8]
            N_sp = int(torch.sum(self.sim.species == sp).item())
            self.sim.init_species_weights(sp, N_sp)
        
        self.sim.attack_radius = 50.0
        self.sim.kill_reward = 100.0
        self.sim.reproduce_threshold = 1000.0
        self.sim.food_positions = torch.empty((0, 2), dtype=torch.float32, device=DEVICE)
        self.sim.food_count = 0
        
        self.sim.step()
        num_survivors = len(self.sim.positions)
        self.assertIn(num_survivors, [1, 2])
        if num_survivors == 1:
            self.assertEqual(self.sim.species[0].item(), 0)
            self.assertTrue(178.0 < self.sim.energy[0].item() < 182.0)
        else:
            self.assertTrue(torch.all(self.sim.species == 1))
            self.assertTrue(torch.all(self.sim.energy > 59.0))
            self.assertTrue(torch.all(self.sim.energy < 61.0))

    def test_reproduction_cloning_and_mutation(self):
        """Test reproduction triggers when energy > reproduce_threshold and adds mutated child."""
        self.sim.positions = torch.tensor([[150.0, 150.0]], dtype=torch.float32, device=DEVICE)
        self.sim.headings = torch.tensor([0.0], dtype=torch.float32, device=DEVICE)
        self.sim.velocities = torch.zeros((1, 2), dtype=torch.float32, device=DEVICE)
        self.sim.species = torch.tensor([2], dtype=torch.int32, device=DEVICE)
        self.sim.energy = torch.tensor([190.0], dtype=torch.float32, device=DEVICE)
        self.sim.age = torch.tensor([15.0], dtype=torch.float32, device=DEVICE)
        self.sim.memory = torch.zeros((1, 2), dtype=torch.float32, device=DEVICE)
        
        self.sim.enabled_inputs[2] = ["allies", "enemy", "food", "energy"]
        self.sim.hidden_layers_config[2] = [8]
        self.sim.init_species_weights(2, 1)
        
        self.sim.reproduce_threshold = 180.0
        self.sim.reproduce_cost = 0.0
        self.sim.mutation_rate = 0.05
        self.sim.food_positions = torch.empty((0, 2), dtype=torch.float32, device=DEVICE)
        self.sim.food_count = 0
        
        parent_w1 = self.sim.weights[2][0][0].cpu().numpy().copy()
        self.sim.step()
        
        self.assertEqual(len(self.sim.positions), 2)
        self.assertEqual(self.sim.age[0].item(), 16.0)
        self.assertEqual(self.sim.age[1].item(), 0.0)
        
        child_w1 = self.sim.weights[2][0][1].cpu().numpy()
        self.assertFalse(np.allclose(parent_w1, child_w1))
        diff = np.abs(child_w1 - parent_w1)
        self.assertTrue(np.mean(diff) < 0.1)

    def test_save_load_weights(self):
        """Test if save_species_weights saves the longest lived agent and load copies it across all agents."""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            tmp_path = tmp.name
            
        try:
            self.sim.num_species = 4
            self.sim.next_enabled_inputs[3] = ["allies", "enemy", "food", "energy"]
            self.sim.next_hidden_layers_config[3] = [8]
            self.sim.reset_population(pop_size=3)
            
            self.sim.age = torch.zeros(12, dtype=torch.float32, device=DEVICE)
            self.sim.age[9:12] = torch.tensor([10.0, 50.0, 20.0], dtype=torch.float32, device=DEVICE)
            
            w_shape = self.sim.weights[3][0][1].shape
            self.sim.weights[3][0][1] = torch.full(w_shape, 4.2, device=DEVICE)
            
            success, msg = self.sim.save_species_weights(3, tmp_path)
            self.assertTrue(success)
            
            self.sim.reset_population(pop_size=4)
            self.assertFalse(np.allclose(self.sim.weights[3][0].cpu().numpy(), 4.2))
            
            success, msg = self.sim.load_species_weights(3, tmp_path)
            self.assertTrue(success)
            
            self.assertEqual(int(torch.sum(self.sim.species == 3).item()), 4)
            self.assertTrue(np.allclose(self.sim.weights[3][0].cpu().numpy(), 4.2))
            
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_reset_weights_to_random(self):
        """Test if reset_species_weights re-randomizes weights successfully."""
        self.sim.num_species = 3
        self.sim.reset_population(pop_size=3)
        
        w_shape = self.sim.weights[0][0].shape
        self.sim.weights[0][0] = torch.full(w_shape, 7.7, device=DEVICE)
        self.assertTrue(np.allclose(self.sim.weights[0][0].cpu().numpy(), 7.7))
        
        success, msg = self.sim.reset_species_weights(0)
        self.assertTrue(success)
        self.assertFalse(np.allclose(self.sim.weights[0][0].cpu().numpy(), 7.7))

    def test_load_any_to_any_species(self):
        """Test if weights saved from one species can be loaded into a completely different species."""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            tmp_path = tmp.name
            
        try:
            self.sim.num_species = 4
            self.sim.reset_population(pop_size=3)
            
            self.sim.age = torch.zeros(12, dtype=torch.float32, device=DEVICE)
            self.sim.age[6] = 100.0
            
            w_shape = self.sim.weights[2][0][0].shape
            self.sim.weights[2][0][0] = torch.full(w_shape, 9.9, device=DEVICE)
            
            success, msg = self.sim.save_species_weights(2, tmp_path)
            self.assertTrue(success)
            
            success, msg = self.sim.load_species_weights(1, tmp_path)
            self.assertTrue(success)
            
            N_sp1 = int(torch.sum(self.sim.species == 1).item())
            self.assertEqual(N_sp1, 3)
            self.assertTrue(np.allclose(self.sim.weights[1][0].cpu().numpy(), 9.9))
            
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_dynamic_multilayer_propagation(self):
        """Test model forward propagation with deep hidden layer config [16, 8]."""
        self.sim.num_species = 1
        self.sim.next_enabled_inputs[0] = ["borders", "velocity", "memory"]
        self.sim.next_hidden_layers_config[0] = [16, 8]
        self.sim.reset_population(pop_size=2)
        
        self.assertEqual(self.sim.get_input_size(0), 10)
        self.assertEqual(self.sim.get_output_size(0), 4)
        
        self.assertEqual(self.sim.weights[0][0].shape, (2, 10, 16))
        self.assertEqual(self.sim.weights[0][1].shape, (2, 16, 8))
        self.assertEqual(self.sim.weights[0][2].shape, (2, 8, 4))
        
        self.sim.step()
        self.assertEqual(len(self.sim.positions), 2)

    def test_save_load_complex_architecture(self):
        """Test saving and loading of models with custom layers config and custom active inputs."""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            tmp_path = tmp.name
            
        try:
            self.sim.num_species = 2
            self.sim.next_enabled_inputs[1] = ["borders", "memory", "energy"]
            self.sim.next_hidden_layers_config[1] = [12, 6]
            self.sim.reset_population(pop_size=3)
            
            self.sim.age = torch.zeros(6, dtype=torch.float32, device=DEVICE)
            self.sim.age[4] = 200.0
            
            w_shape = self.sim.weights[1][0][1].shape
            self.sim.weights[1][0][1] = torch.full(w_shape, 3.14, device=DEVICE)
            
            success, msg = self.sim.save_species_weights(1, tmp_path)
            self.assertTrue(success)
            
            self.assertEqual(self.sim.enabled_inputs[0], ["allies", "enemy", "food", "energy"])
            self.assertEqual(self.sim.hidden_layers_config[0], [8])
            
            success, msg = self.sim.load_species_weights(0, tmp_path)
            self.assertTrue(success)
            
            self.assertEqual(self.sim.enabled_inputs[0], ["borders", "memory", "energy"])
            self.assertEqual(self.sim.hidden_layers_config[0], [12, 6])
            self.assertTrue(np.allclose(self.sim.weights[0][0].cpu().numpy(), 3.14))
            
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_disable_combat(self):
        """Test that disabling combat prevents agents of different species from attacking/killing each other."""
        self.sim.positions = torch.tensor([
            [200.0, 200.0],
            [201.0, 201.0],
        ], dtype=torch.float32, device=DEVICE)
        self.sim.headings = torch.tensor([0.0, 0.0], dtype=torch.float32, device=DEVICE)
        self.sim.velocities = torch.zeros((2, 2), dtype=torch.float32, device=DEVICE)
        self.sim.species = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
        self.sim.energy = torch.tensor([80.0, 50.0], dtype=torch.float32, device=DEVICE)
        self.sim.age = torch.zeros(2, dtype=torch.float32, device=DEVICE)
        self.sim.memory = torch.zeros((2, 2), dtype=torch.float32, device=DEVICE)
        
        self.sim.weights = {}
        self.sim.biases = {}
        for sp in [0, 1]:
            self.sim.enabled_inputs[sp] = ["allies", "enemy", "food", "energy"]
            self.sim.hidden_layers_config[sp] = [8]
            N_sp = int(torch.sum(self.sim.species == sp).item())
            self.sim.init_species_weights(sp, N_sp)
            
        self.sim.attack_radius = 50.0
        self.sim.kill_reward = 100.0
        self.sim.food_positions = torch.empty((0, 2), dtype=torch.float32, device=DEVICE)
        self.sim.food_count = 0
        
        # Disable combat
        self.sim.combat_enabled = False
        
        self.sim.step()
        
        # Both agents should survive since combat is disabled
        self.assertEqual(len(self.sim.positions), 2)
        # Energy should only decrease by metabolism, not wiped out
        self.assertTrue(self.sim.energy[0].item() > 70.0)
        self.assertTrue(self.sim.energy[1].item() > 40.0)

    def test_extinction_weight_save(self):
        """Test if weights of species are saved on extinction when save_on_extinction is enabled."""
        import tempfile
        import shutil
        
        # Create temp dir for running this test to avoid messing up the actual Pesos folder
        temp_dir = tempfile.mkdtemp()
        orig_cwd = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            self.sim.num_species = 2
            self.sim.positions = torch.tensor([[100.0, 100.0], [200.0, 200.0]], dtype=torch.float32, device=DEVICE)
            self.sim.headings = torch.tensor([0.0, 0.0], dtype=torch.float32, device=DEVICE)
            self.sim.velocities = torch.zeros((2, 2), dtype=torch.float32, device=DEVICE)
            self.sim.species = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
            self.sim.energy = torch.tensor([5.0, 100.0], dtype=torch.float32, device=DEVICE)
            self.sim.age = torch.tensor([50.0, 10.0], dtype=torch.float32, device=DEVICE)
            self.sim.memory = torch.zeros((2, 2), dtype=torch.float32, device=DEVICE)
            
            # Setup weights
            for sp in [0, 1]:
                self.sim.enabled_inputs[sp] = ["energy"]
                self.sim.hidden_layers_config[sp] = []
                self.sim.init_species_weights(sp, 1)
                
            # Set specific weight for species 0 so we can check it later
            w_shape = self.sim.weights[0][0].shape
            self.sim.weights[0][0] = torch.full(w_shape, 8.8, device=DEVICE)
            
            # Enable saving, disable reintroduction for now
            self.sim.save_on_extinction = True
            self.sim.auto_reintroduce = False
            self.sim.base_metabolic_cost = 10.0  # Force starvation
            self.sim.food_count = 0
            self.sim.food_positions = torch.empty((0, 2), dtype=torch.float32, device=DEVICE)
            
            self.sim.step()
            
            # Species 0 should be extinct (removed from self.species)
            self.assertFalse(0 in self.sim.species)
            
            # File should have been saved
            from aquario_evolutivo import SPECIES_NAMES
            filename = f"ultimo_peso_{SPECIES_NAMES[0].lower()}.npz"
            filepath = os.path.join("Pesos", filename)
            self.assertTrue(os.path.exists(filepath))
            
            # Check saved content
            with np.load(filepath) as data:
                self.assertTrue(np.allclose(data["weights_0"], 8.8))
            
        finally:
            os.chdir(orig_cwd)
            shutil.rmtree(temp_dir)

    def test_extinction_auto_reintroduce(self):
        """Test if species is reintroduced on extinction when auto_reintroduce is enabled."""
        import tempfile
        import shutil
        
        temp_dir = tempfile.mkdtemp()
        orig_cwd = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            self.sim.num_species = 2
            self.sim.positions = torch.tensor([[100.0, 100.0], [200.0, 200.0]], dtype=torch.float32, device=DEVICE)
            self.sim.headings = torch.tensor([0.0, 0.0], dtype=torch.float32, device=DEVICE)
            self.sim.velocities = torch.zeros((2, 2), dtype=torch.float32, device=DEVICE)
            self.sim.species = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
            self.sim.energy = torch.tensor([5.0, 100.0], dtype=torch.float32, device=DEVICE)
            self.sim.age = torch.tensor([50.0, 10.0], dtype=torch.float32, device=DEVICE)
            self.sim.memory = torch.zeros((2, 2), dtype=torch.float32, device=DEVICE)
            
            for sp in [0, 1]:
                self.sim.enabled_inputs[sp] = ["energy"]
                self.sim.hidden_layers_config[sp] = []
                self.sim.init_species_weights(sp, 1)
                
            w_shape = self.sim.weights[0][0].shape
            self.sim.weights[0][0] = torch.full(w_shape, 7.7, device=DEVICE)
            
            # Enable both save and reintroduce
            self.sim.save_on_extinction = True
            self.sim.auto_reintroduce = True
            self.sim.reintroduce_size = 5
            self.sim.base_metabolic_cost = 10.0
            self.sim.food_count = 0
            self.sim.food_positions = torch.empty((0, 2), dtype=torch.float32, device=DEVICE)
            
            self.sim.step()
            
            # Species 0 should be reintroduced!
            # It should have reintroduce_size (5) agents
            N_sp0 = int(torch.sum(self.sim.species == 0).item())
            self.assertEqual(N_sp0, 5)
            
            # Agent 0 should be an exact clone of the last surviving agent (7.7)
            self.assertTrue(np.allclose(self.sim.weights[0][0][0].cpu().numpy(), 7.7))
            # Other agents should be close to 7.7 with slight mutation noise
            self.assertTrue(np.allclose(self.sim.weights[0][0].cpu().numpy(), 7.7, atol=1.0))
            
            # Reintroduced agents should have age 0
            ages_sp0 = self.sim.age[self.sim.species == 0]
            self.assertTrue(torch.all(ages_sp0 == 0.0))
            
        finally:
            os.chdir(orig_cwd)
            shutil.rmtree(temp_dir)

    def test_population_control(self):
        """Test if apply_population_control reduces the population of a species when it exceeds max_pop_threshold."""
        self.sim.num_species = 1
        # Start with 5 agents for species 0
        self.sim.positions = torch.tensor([
            [10.0, 10.0],
            [20.0, 20.0],
            [30.0, 30.0],
            [40.0, 40.0],
            [50.0, 50.0]
        ], dtype=torch.float32, device=DEVICE)
        self.sim.headings = torch.zeros(5, dtype=torch.float32, device=DEVICE)
        self.sim.velocities = torch.zeros((5, 2), dtype=torch.float32, device=DEVICE)
        self.sim.species = torch.tensor([0, 0, 0, 0, 0], dtype=torch.int32, device=DEVICE)
        self.sim.energy = torch.full((5,), 100.0, dtype=torch.float32, device=DEVICE)
        # Give them different ages (longest surviving are agents 4 and 2)
        self.sim.age = torch.tensor([10.0, 20.0, 100.0, 5.0, 200.0], dtype=torch.float32, device=DEVICE)
        self.sim.memory = torch.zeros((5, 2), dtype=torch.float32, device=DEVICE)
        
        self.sim.enabled_inputs[0] = ["energy"]
        self.sim.hidden_layers_config[0] = []
        self.sim.init_species_weights(0, 5)
        
        # Set weights to match their indices for verification
        for idx in range(5):
            self.sim.weights[0][0][idx] = idx * 1.1
            
        # Apply population control: threshold is 3, keep 40% (which is 2 agents)
        self.sim.apply_population_control(max_pop_threshold=3, keep_percentage=40.0)
        
        # Total population should be reduced to 2
        self.assertEqual(len(self.sim.positions), 2)
        
        # The kept agents should be the ones with ages 200.0 (index 4) and 100.0 (index 2)
        self.assertIn(200.0, self.sim.age.tolist())
        self.assertIn(100.0, self.sim.age.tolist())
        
        # Verify by their weights
        w_values = self.sim.weights[0][0].cpu().numpy().flatten()
        self.assertIn(4.4, w_values)
        self.assertIn(2.2, w_values)

    def test_predation_matrix_combat(self):
        """Test directed predation matrix in combat resolution."""
        self.sim.positions = torch.tensor([
            [200.0, 200.0],
            [201.0, 201.0],
        ], dtype=torch.float32, device=DEVICE)
        self.sim.headings = torch.tensor([0.0, 0.0], dtype=torch.float32, device=DEVICE)
        self.sim.velocities = torch.zeros((2, 2), dtype=torch.float32, device=DEVICE)
        self.sim.species = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
        self.sim.energy = torch.tensor([50.0, 50.0], dtype=torch.float32, device=DEVICE)
        self.sim.age = torch.zeros(2, dtype=torch.float32, device=DEVICE)
        self.sim.memory = torch.zeros((2, 2), dtype=torch.float32, device=DEVICE)
        
        for sp in [0, 1]:
            self.sim.enabled_inputs[sp] = ["energy"]
            self.sim.hidden_layers_config[sp] = []
            self.sim.init_species_weights(sp, 1)
            
        self.sim.attack_radius = 50.0
        self.sim.food_positions = torch.empty((0, 2), dtype=torch.float32, device=DEVICE)
        self.sim.food_count = 0
        
        # Species 0 preys on 1, but Species 1 CANNOT prey on 0
        self.sim.predation_matrix.fill(False)
        self.sim.predation_matrix[0, 1] = True
        self.sim.predation_matrix[1, 0] = False
        self.sim.kill_reward_matrix[0, 1] = 60.0
        
        self.sim.step()
        
        # Species 0 should survive and consume Species 1
        self.assertEqual(len(self.sim.positions), 1)
        self.assertEqual(self.sim.species[0].item(), 0)
        # Energy should be initial (50.0) - metabolism (~0.05) - attack_cost (50.0) + reward (60.0) = ~59.95
        self.assertTrue(55.0 < self.sim.energy[0].item() < 65.0)

    def test_species_diet_map_food(self):
        """Test species diet restrictions for eating map food."""
        self.sim.positions = torch.tensor([
            [100.0, 100.0], # Agent 0 (Species 0 - Herbivore)
            [200.0, 200.0], # Agent 1 (Species 1 - Obligate Carnivore)
        ], dtype=torch.float32, device=DEVICE)
        self.sim.headings = torch.tensor([0.0, 0.0], dtype=torch.float32, device=DEVICE)
        self.sim.velocities = torch.zeros((2, 2), dtype=torch.float32, device=DEVICE)
        self.sim.species = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
        self.sim.energy = torch.tensor([50.0, 50.0], dtype=torch.float32, device=DEVICE)
        self.sim.age = torch.zeros(2, dtype=torch.float32, device=DEVICE)
        self.sim.memory = torch.zeros((2, 2), dtype=torch.float32, device=DEVICE)
        
        for sp in [0, 1]:
            self.sim.enabled_inputs[sp] = ["energy"]
            self.sim.hidden_layers_config[sp] = []
            self.sim.init_species_weights(sp, 1)
            
        # Place food right on top of both agents
        self.sim.food_positions = torch.tensor([
            [100.0, 100.0],
            [200.0, 200.0]
        ], dtype=torch.float32, device=DEVICE)
        self.sim.food_count = 2
        self.sim.food_energy = 30.0
        
        # Set diet: Species 0 can eat map food, Species 1 cannot
        self.sim.can_eat_map_food[0] = True
        self.sim.can_eat_map_food[1] = False
        self.sim.combat_enabled = False
        
        self.sim.step()
        
        # Agent 0 (Herbivore) should have consumed food (+30 energy)
        self.assertTrue(self.sim.energy[0].item() > 70.0)
        # Agent 1 (Carnivore) should NOT have consumed food (only metabolic decay)
        self.assertTrue(self.sim.energy[1].item() < 50.0)

    def test_prey_and_predator_sensors(self):
        """Test construction of prey and predator sensor inputs."""
        self.sim.num_species = 3
        # Species 0 prey on Species 1. Species 2 preys on Species 0.
        self.sim.predation_matrix.fill(False)
        self.sim.predation_matrix[0, 1] = True
        self.sim.predation_matrix[2, 0] = True
        
        self.sim.positions = torch.tensor([
            [100.0, 100.0], # Agent 0 (Species 0)
            [100.0, 150.0], # Agent 1 (Species 1 - Prey of 0)
            [150.0, 100.0]  # Agent 2 (Species 2 - Predator of 0)
        ], dtype=torch.float32, device=DEVICE)
        self.sim.headings = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=DEVICE)
        self.sim.velocities = torch.zeros((3, 2), dtype=torch.float32, device=DEVICE)
        self.sim.species = torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE)
        self.sim.energy = torch.tensor([100.0, 100.0, 100.0], dtype=torch.float32, device=DEVICE)
        self.sim.age = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        self.sim.memory = torch.zeros((3, 2), dtype=torch.float32, device=DEVICE)
        
        self.sim.enabled_inputs[0] = ["prey", "predator"]
        self.sim.hidden_layers_config[0] = [8]
        self.sim.init_species_weights(0, 1)
        
        X_S0 = self.sim.construct_inputs(0, torch.tensor([0], device=DEVICE))
        # Input size should be 4 (2 for prey + 2 for predator)
        self.assertEqual(X_S0.shape, (1, 1, 4))
        
        # Distances: prey (dist 50 / vision 250 = 0.2), predator (dist 50 / vision 250 = 0.2)
        prey_dist = X_S0[0, 0, 0].item()
        predator_dist = X_S0[0, 0, 2].item()
        self.assertAlmostEqual(prey_dist, 0.2, places=2)
        self.assertAlmostEqual(predator_dist, 0.2, places=2)

    def test_deep_neural_network_layers(self):
        """Test creation and execution of deep networks with 4 hidden layers [32, 24, 16, 8]."""
        self.sim.num_species = 1
        self.sim.next_enabled_inputs[0] = ["prey", "predator", "energy", "memory"]
        self.sim.next_hidden_layers_config[0] = [32, 24, 16, 8]
        self.sim.reset_population(pop_size=3)
        
        # 2 (prey) + 2 (predator) + 1 (energy) + 2 (memory) = 7 inputs
        self.assertEqual(self.sim.get_input_size(0), 7)
        self.assertEqual(self.sim.get_output_size(0), 4) # 2 movement + 2 memory
        
        # Check layers shape
        weights_0 = self.sim.weights[0]
        self.assertEqual(len(weights_0), 5) # 4 hidden + 1 output = 5 transitions
        self.assertEqual(weights_0[0].shape, (3, 7, 32))
        self.assertEqual(weights_0[1].shape, (3, 32, 24))
        self.assertEqual(weights_0[2].shape, (3, 24, 16))
        self.assertEqual(weights_0[3].shape, (3, 16, 8))
        self.assertEqual(weights_0[4].shape, (3, 8, 4))
        
        # Step simulation to verify tensor execution without errors
        self.sim.step()
        self.assertEqual(len(self.sim.positions), 3)

    def test_export_import_scenario(self):
        """Test full scenario export and import including parameters, food web, architectures, and weights."""
        self.sim.num_species = 3
        self.sim.food_count = 250
        self.sim.food_energy = 35.0
        self.sim.kill_reward = 120.0
        self.sim.attack_radius = 25.0
        self.sim.mutation_rate = 0.25
        self.sim.combat_enabled = False
        
        self.sim.can_eat_map_food = [True, False, True, False, False, False]
        self.sim.predation_matrix.fill(False)
        self.sim.predation_matrix[0, 1] = True
        self.sim.kill_reward_matrix[0, 1] = 95.0
        
        self.sim.enabled_inputs[0] = ["borders", "energy", "memory"]
        self.sim.next_enabled_inputs[0] = ["borders", "energy", "memory"]
        self.sim.hidden_layers_config[0] = [16, 8]
        self.sim.next_hidden_layers_config[0] = [16, 8]
        self.sim.reset_population(pop_size=3)
        
        # Set specific weight to verify restoration
        w_shape = self.sim.weights[0][0].shape
        self.sim.weights[0][0] = torch.full(w_shape, 5.5, device=DEVICE)
        
        scenario_dict = self.sim.export_scenario_dict()
        
        # Modify simulation parameters
        self.sim.food_count = 10
        self.sim.food_energy = 1.0
        self.sim.combat_enabled = True
        self.sim.enabled_inputs[0] = ["food"]
        self.sim.next_enabled_inputs[0] = ["food"]
        self.sim.hidden_layers_config[0] = [8]
        self.sim.next_hidden_layers_config[0] = [8]
        self.sim.reset_population(pop_size=2)
        
        # Import scenario back
        success, msg = self.sim.import_scenario_dict(scenario_dict, apply_weights=True)
        self.assertTrue(success)
        
        self.assertEqual(self.sim.num_species, 3)
        self.assertEqual(self.sim.food_count, 250)
        self.assertEqual(self.sim.food_energy, 35.0)
        self.assertEqual(self.sim.kill_reward, 120.0)
        self.assertEqual(self.sim.attack_radius, 25.0)
        self.assertEqual(self.sim.mutation_rate, 0.25)
        self.assertFalse(self.sim.combat_enabled)
        
        self.assertEqual(self.sim.can_eat_map_food, [True, False, True, False, False, False])
        self.assertTrue(self.sim.predation_matrix[0, 1])
        self.assertFalse(self.sim.predation_matrix[1, 0])
        self.assertEqual(self.sim.kill_reward_matrix[0, 1], 95.0)
        
        self.assertEqual(self.sim.enabled_inputs[0], ["borders", "energy", "memory"])
        self.assertEqual(self.sim.hidden_layers_config[0], [16, 8])
        self.assertTrue(np.allclose(self.sim.weights[0][0].cpu().numpy(), 5.5))

    def test_save_load_scenario_file(self):
        """Test saving and loading scenario configuration JSON files."""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name
            
        try:
            self.sim.num_species = 2
            self.sim.food_count = 180
            self.sim.enabled_inputs[1] = ["allies", "enemy", "prey"]
            self.sim.next_enabled_inputs[1] = ["allies", "enemy", "prey"]
            self.sim.hidden_layers_config[1] = [32, 16]
            self.sim.next_hidden_layers_config[1] = [32, 16]
            self.sim.reset_population(pop_size=4)
            
            w_shape = self.sim.weights[1][0].shape
            self.sim.weights[1][0] = torch.full(w_shape, 3.3, device=DEVICE)
            
            success, msg = self.sim.save_scenario(tmp_path)
            self.assertTrue(success)
            self.assertTrue(os.path.exists(tmp_path))
            
            # Reset to defaults
            self.sim = Simulation()
            self.assertNotEqual(self.sim.food_count, 180)
            
            # Load scenario from file
            success, msg = self.sim.load_scenario(tmp_path)
            self.assertTrue(success)
            
            self.assertEqual(self.sim.num_species, 2)
            self.assertEqual(self.sim.food_count, 180)
            self.assertEqual(self.sim.enabled_inputs[1], ["allies", "enemy", "prey"])
            self.assertEqual(self.sim.hidden_layers_config[1], [32, 16])
            self.assertTrue(np.allclose(self.sim.weights[1][0].cpu().numpy(), 3.3))
            
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_reset_population_preserve_weights(self):
        """Test that reset_population(preserve_weights=True) retains trained/custom species weights."""
        self.sim.num_species = 2
        self.sim.reset_population(pop_size=3)
        
        w_shape = self.sim.weights[0][0].shape
        self.sim.weights[0][0] = torch.full(w_shape, 6.6, device=DEVICE)
        
        # Reset population with preserve_weights=True
        self.sim.reset_population(pop_size=3, preserve_weights=True)
        
        # Weights should be preserved from before the reset
        self.assertTrue(np.allclose(self.sim.weights[0][0].cpu().numpy(), 6.6))

if __name__ == '__main__':
    unittest.main()


