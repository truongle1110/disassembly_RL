import numpy as np

from package.env.component import Component
from package.utility.structural_dependence import compute_affected_components
from package.utility.action_manipulation import check_wrong_action, compute_intervention_gain


class System:
    def __init__(self, structure_function, **params):
        # Configure system's parameters
        self.n_components = params['n_components']
        self.n_c_states = params['n_c_states']
        self.n_c_actions = params['n_c_actions']
        self.n_types = params['n_types']
        # self.interaction_matrix = np.array(params['interaction_matrix'])
        self.alpha = params['alpha']
        #######
        self.disassembly_matrix = np.array(params['disassembly_matrix'])
        self.theta = np.array(params['theta'])
        self.delta_cap = params['delta_cap']
        # Component-specific degradation parameters
        self.p_frag = np.array(params.get('p_frag', [1.5] * self.n_components))
        self.gamma_min = np.array(params.get('gamma_min', [0.2] * self.n_components))
        self.gamma_max = np.array(params.get('gamma_max', [3.0] * self.n_components))
        #######
        self.structure_function = structure_function

        # Config parmeters for computing cost
        self.c_0 = params['system_setup_cost']
        self.c_t = params['component_setup_cost']
        self.c_ins = params['inspection_cost']
        self.c_r = params['replacement_cost']
        self.c_dis = params['disassembly_cost']
        self.c_dt = params['downtime_cost']
        self.c_penalty = params['penalty_cost']
        self.eta = params['imperfect_constant']

        # List holds all components
        type_temp = params['types']
        # Check if component-specific matrices are provided
        if 'matrix_components' in params:
            # Use individual matrix for each component
            P_components = params['matrix_components']
            self.component = [Component(P_components[i], type_c=type_temp[i]) for i in range(self.n_components)]
        else:
            # Fallback to type-based matrices (original behavior)
            P_type = np.array(params['matrix_type'])
            self.component = [Component(P_type[type_temp[i]], type_c=type_temp[i]) for i in range(self.n_components)]

    @property
    def state(self):
        return np.array([component.state for component in self.component], dtype=int)

    @state.setter
    def state(self, value):
        for component, val in zip(self.component, value):
            component.state = val

    def reset(self):
        """ Reset all components to as good as new (state number zero) """
        for component in self.component:
            component.reset()


    def _degrade(self, is_structural_dependence, maintained_components=None, replaced_components=None):
        """ 
        Compute system's state s_{k+1} from state after maintenance s'_k 
        
        Args:
            is_structural_dependence: bool, whether to consider structural dependencies
            maintained_components: list of int, indices of components being maintained
            replaced_components: list of int, indices of components being replaced
        """
        # Reset transition matrices for replaced components (they get fresh P_0)
        if replaced_components is not None:
            for i in replaced_components:
                self.component[i].reset_transition_matrix()
        
        if is_structural_dependence:
            G = maintained_components if maintained_components is not None else []
            D = self.disassembly_matrix
            
            # Compute affected components (Ω_D(G)) using helper function
            omega = compute_affected_components(D, G)
            
            # Only update affected components' transition matrices (skip replaced ones)
            for i, component in enumerate(self.component):
                if i in omega and (replaced_components is None or i not in replaced_components):
                    component.update_transition_matrix(
                        theta=self.theta[i],
                        delta_cap=self.delta_cap,
                        p_frag=self.p_frag[i],
                        gamma_min=self.gamma_min[i],
                        gamma_max=self.gamma_max[i]
                    )

        # Let all components degrade using their current P matrices
        for component in self.component:
            component.degrade()



    # def _degrade(self, is_structural_dependence):
    #     """ This function compute system' state s_{k+1} from state after maintenance s'_k """

    #     if is_structural_dependence:
    #         # Compute tau
    #         tau = compute_tau(self.state, self.n_components, self.n_c_states, self.interaction_matrix, self.alpha)

    #         # Update component transition matrix
    #         for i in range(self.n_components):
    #             self.component[i].update_transition_matrix(tau[i])

    #     for component in self.component:
    #         component.degrade()

    def _is_system_failed(self, state):
        """
        This function aims at checking wheather or not the system is failed at inspection time

        Args:
            state: system state before maintenance

        Returns: 0 if the system sitll functioning or 1 if the system is in failed state
        """

        # s is the array with size of n_components elements
        # Each element of s expresses component's state corresponding its order
        # If s[i] = 0 ---> Component i is in failed state
        # If s[i] = 1 ---> Component i is still functioning

        s = np.ones((self.n_components,))
        for i in range(self.n_components):
            if state[i] == self.n_c_states - 1:
                s[i] = 0

        # Check whether the system is still functioning
        # s_system = 0 ---> The system is still functioning
        # s_system = 1 ---> The system fails
        s_system = 1.0 - self.structure_function(s)

        return s_system

    def _compute_total_cost(self, state, action, action_wrong, intervention_gain):
        if action_wrong:
            total_cost = self.c_penalty
            return total_cost
        else:
            # Check whether system is failed
            I_dt = self._is_system_failed(state)

            # Compute number of components being maintained
            n_maintained_components = np.where(action > 0, 1, 0).sum()

            # Compute number of maintained components for each types
            n_maintained_components_type = np.zeros(self.n_types, dtype=int)

            for idx, a in enumerate(action):
                if a > 0:
                    n_maintained_components_type[self.component[idx].type_c] += 1

            # Compute disassembly cost for affected components
            maintained_components = [i for i, a in enumerate(action) if a > 0]
            affected_components = compute_affected_components(self.disassembly_matrix, maintained_components)
            disassembly_cost = sum(self.c_dis[j] for j in affected_components)

            # Compute individual costs
            individual_cost = np.zeros(self.n_components)
            for i in range(self.n_components):
                type_index = self.component[i].type_c
                if action[i] != 0:
                    cost = self.c_r[type_index] * (intervention_gain[i] / state[i]) ** self.eta[type_index]
                    individual_cost[i] = self.c_ins[type_index] + self.c_0 + self.c_t[type_index] + cost
                else:
                    individual_cost[i] = self.c_ins[type_index]

            # Compute total cost
            save_c_0 = 0.0 if n_maintained_components == 0 else (n_maintained_components - 1) * self.c_0

            save_c_t = 0.0
            for idx, n in enumerate(n_maintained_components_type):
                if n != 0:
                    save_c_t += (n - 1) * self.c_t[idx]

            total_cost = individual_cost.sum() - save_c_0 - save_c_t + disassembly_cost + I_dt * self.c_dt
            return total_cost

    # def perform_action(self, action, is_structural_dependence):
    #     # Check worng action
    #     is_action_wrong = check_wrong_action(self.state, action, self.n_components,  self.n_c_states)

    #     # Compute intervention gain
    #     intervention_gain = compute_intervention_gain(self.state, action, is_action_wrong, self.n_components)

    #     # Compute cost
    #     cost = self._compute_total_cost(self.state, action, is_action_wrong, intervention_gain)

    #     # Implement action
    #     for i in range(self.n_components):
    #         self.component[i].perform_action(intervention_gain[i])

    #     # Let the system degrade gradually
    #     self._degrade(is_structural_dependence)

    #     return self.state, cost


    def perform_action(self, action, is_structural_dependence):
        # Check wrong action
        is_action_wrong = check_wrong_action(self.state, action, self.n_components, self.n_c_states)

        # Compute intervention gain
        intervention_gain = compute_intervention_gain(self.state, action, is_action_wrong, self.n_components)

        # Get indices of components being maintained (non-zero action)
        maintained_components = [i for i, a in enumerate(action) if a > 0]
        # Get indices of components being replaced (action = max)
        replaced_components = [i for i, a in enumerate(action) if a == self.n_c_actions - 1]

        # Compute cost
        cost = self._compute_total_cost(self.state, action, is_action_wrong, intervention_gain)

        # Implement action (change component states)
        for i in range(self.n_components):
            self.component[i].perform_action(intervention_gain[i])

        # Let the system degrade gradually, passing maintained and replaced components
        self._degrade(is_structural_dependence, 
                     maintained_components=maintained_components,
                     replaced_components=replaced_components)

        return self.state, cost


    def reward_function(self, state, action, intervention_gain):
        # Check worng action
        action_wrong = check_wrong_action(state, action, self.n_components, self.n_c_states)
        cost = self._compute_total_cost(state, action, action_wrong, intervention_gain)
        if action_wrong:
            state_am = state.copy()
        else:
            state_am = state - intervention_gain
        return -cost, state_am


if __name__ == '__main__':
    # Load parameters from config/env/env.yaml and the structure function from
    # config/env/system_structure.py so the demo uses the same inputs as your
    # training/evaluation pipeline.
    import os
    from pathlib import Path
    import importlib.util

    # Attempt to import pyyaml; if missing, instruct the user to install it
    try:
        import yaml
    except Exception as e:
        raise RuntimeError(
            "PyYAML is required to load config/env/env.yaml. Install it with: pip install pyyaml"
        ) from e

    # Resolve repository root relative to this file
    repo_root = Path(__file__).resolve().parents[2]
    env_yaml = repo_root / 'config' / 'env' / 'env.yaml'
    system_structure_py = repo_root / 'config' / 'env' / 'system_structure.py'

    if not env_yaml.exists():
        raise FileNotFoundError(f"env.yaml not found at expected location: {env_yaml}")
    if not system_structure_py.exists():
        raise FileNotFoundError(f"system_structure.py not found at expected location: {system_structure_py}")

    # Load YAML
    with env_yaml.open('r', encoding='utf-8') as fh:
        cfg = yaml.safe_load(fh)

    # The YAML keys are strings; System expects keys like 'n_components', 'matrix_type', etc.
    params = cfg.copy()

    # Load the structure_function from the python file (not imported as a package)
    spec = importlib.util.spec_from_file_location('system_structure', str(system_structure_py))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    structure_function = getattr(module, 'structure_function')

    # Instantiate System with parameters from env.yaml
    my_system = System(structure_function, **params)

    # print("Initial state:", my_system.state)
    # print("\nBaseline transition matrices:")
    # for i, comp in enumerate(my_system.component):
    #     print(f"Component {i} (type {comp.type_c}):")
    #     print(comp.P_0)

    # # Try maintaining component 2
    # action = np.zeros(my_system.n_components, dtype=int)
    # action[2] = 1  # Maintain component 2
    # action[3] = 0
    
    # print("\nPerforming maintenance on component 2...")
    # state_after, cost = my_system.perform_action(action, is_structural_dependence=True)
    
    # print("\nUpdated matrices after maintenance (notice effects on connected components):")
    # for i, comp in enumerate(my_system.component):
    #     print(f"\nComponent {i} (type {comp.type_c}):")
    #     print(comp.P)




    print("State before degrade:", my_system.state)

    # Print baseline matrices (P_0) and current P before any update
    print('\n--- Baseline transition matrices (P_0) and current P (before degrade) ---')
    for i, comp in enumerate(my_system.component):
        print(f'Component {i} P_0:\n{comp.P_0}')
        print(f'Component {i} P (before):\n{comp.P}')
        print(f'Component {i} type:\n{comp.type_c}')

    # Demonstrate one degrade step (this will update P using tau and then sample new states)
    my_system._degrade(is_structural_dependence=True)
    print('\nState after degrade (with structural dependence):', my_system.state)

    # Print updated transition matrices (P) after tau-based update
    print('\n--- Updated transition matrices (P) after degrade ---')
    for i, comp in enumerate(my_system.component):
        print(f'Component {i} P (after):\n{comp.P}')

    ##############
    print('\n--- Now testing 1 ---')

    # Example: perform no maintenance (this will also call _degrade internally afterwards)
    action = np.zeros(my_system.n_components, dtype=int)
    state_after, cost = my_system.perform_action(action, is_structural_dependence=True)
    print('\nAfter no-op action: state=', state_after, 'cost=', cost)

    # Print matrices again to see any further changes from the perform_action call
    print('\n--- Transition matrices (P) after perform_action (and subsequent degrade) ---')
    for i, comp in enumerate(my_system.component):
        print(f'Component {i} P (final):\n{comp.P}')


    ###############
    print('\n--- Now testing 2 ---')
    # Try maintaining component 2
    action = np.zeros(my_system.n_components, dtype=int)
    action[2] = 1  # Maintain component 2
    action[3] = 2

    state_after, cost = my_system.perform_action(action, is_structural_dependence=True)

    print("\nUpdated matrices after maintenance (notice effects on connected components):")
    for i, comp in enumerate(my_system.component):
        print(f"\nComponent {i} (type {comp.type_c}):")
        print(comp.P)

    print('\nAfter action: state=', state_after, 'cost=', cost)



    ###############
    print('\n--- Now testing 3 ---')
    action = np.zeros(my_system.n_components, dtype=int)
    action[2] = 1 
    action[3] = 2
    action[4] = 1

    state_after, cost = my_system.perform_action(action, is_structural_dependence=True)

    print("\nUpdated matrices after maintenance (notice effects on connected components):")
    for i, comp in enumerate(my_system.component):
        print(f"\nComponent {i} (type {comp.type_c}):")
        print(comp.P)

    print('\nAfter action: state=', state_after, 'cost=', cost)