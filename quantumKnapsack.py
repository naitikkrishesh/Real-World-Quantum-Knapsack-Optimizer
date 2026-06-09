# importing data from CSV file using pandas
import click
import pandas as pd
import numpy as np

def parse_inputs(data_file, capacity):
    
    df = pd.read_csv(data_file, names=['value', 'weight'])

    if not capacity:
        capacity = int(0.8 * sum(df['weight']))
        print("\nDefault weight capacity to 80% of total: {}".format(str(capacity)))
    
    
    # converting df to items, List of dictionaries
    items = []
    for i, row in df.iterrows():
        items.append({
        "value": int(row['value']),
        "weight": int(row['weight'])
    })
    return items, capacity


# optimization imports
from qiskit_optimization import QuadraticProgram                   
from qiskit_optimization.converters import QuadraticProgramToQubo  
from qiskit_optimization.algorithms import MinimumEigenOptimizer       
from qiskit_optimization.minimum_eigensolvers import QAOA             
from qiskit_optimization.optimizers import COBYLA , SPSA                   
from qiskit.primitives import StatevectorSampler
from qiskit_ibm_runtime import SamplerV2
from qiskit_optimization.minimum_eigensolvers import NumPyMinimumEigensolver


def build_knapsack_qp(items, capacity):
    
    num_items = len(items)
    print("\nQuadratic Program initialization for {} items.".format(str(num_items)))

    qp = QuadraticProgram()

    for i, item in enumerate(items):
        
        qp.binary_var(f"x{i}")
        
    # Objective is to maximize the total value
    qp.maximize(linear={f"x{i}" : item['value'] for i , item in enumerate(items) })
        
    # Constraint is to keep the sum of items' weights less than or equal to capacity
    qp.linear_constraint(
    linear={f"x{i}": item['weight'] for i, item in enumerate(items)},
    sense = "<=",
    rhs = capacity,
    name = 'weight limit'
    )
    return qp


def get_backend():
    # Load the Qiskit Runtime service
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    # Load the Qiskit Runtime service

    # Syntax for first saving your token.  Delete these lines after saving your credentials. naitikkrishesh
    QiskitRuntimeService.save_account(channel='ibm_quantum_platform', instance = '', token='', overwrite=True, set_as_default=True)
    
    # service = QiskitRuntimeService(channel='ibm_quantum_platform')



    # Load saved credentials
    service = QiskitRuntimeService()
    # Load the Runtime primitive and session
    # from qiskit_ibm_runtime import (
    #     SamplerV2 as Sampler,
    #     EstimatorV2 as Estimator,
    # )
    # Use the least busy backend, or uncomment the loading of a specific backend like "ibm_brisbane".
    backend = service.least_busy(operational=True, simulator=False)
    # backend = service.backend("ibm_brisbane")
    # print(backend.name)
    # return backend;


def solve_on_real_quantum_hardware(items , qp):
    # transpilation for reaal quanrum backend 
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    backend = get_backend()
    # print(backend.name)
    pm = generate_preset_pass_manager(
        backend=backend,
        optimization_level=1
    )
    convertor = QuadraticProgramToQubo(penalty=10)
    qubo = convertor.convert(qp)

    optimizer = COBYLA(maxiter=30)
    qaoa = QAOA(sampler=SamplerV2(backend), optimizer=optimizer, pass_manager=pm ,  reps=1)  # reps = p layers
    
    
    solver = MinimumEigenOptimizer(qaoa)
    result = solver.solve(qp)

    solution_formatter(result , items)     



def solve_on_simulator(items , qp):
    
    convertor = QuadraticProgramToQubo(penalty=10)
    qubo = convertor.convert(qp)

    optimizer = COBYLA(maxiter=30)

    qaoa = QAOA(sampler=StatevectorSampler(), optimizer=optimizer, reps=1 )

    solver = MinimumEigenOptimizer(NumPyMinimumEigensolver())
    result = solver.solve(qp)
 
    solution_formatter(result , items)



def solution_formatter(result , items):
    
    selected_item_indices = []
    for i, val in enumerate(result.x):
        if val == 1:
            selected_item_indices.append(i)

    if not len(selected_item_indices):
        raise ValueError("No feasible solution found")

    print("\nSelected items indices (in binary)", result.x)        # [1, 0, 1, ...] binary
     

    selected_items = [items[i] for i in selected_item_indices]
    selected_weight = [items[i]['weight'] for i in selected_item_indices]

    print("\nSelected item indices (0-indexed):", selected_item_indices)
    print("\nSelected items: {} \n\n Total value of selected items: {}".format(selected_items,result.fval))
    print("\nTotal weight of selected items: {}".format(sum(selected_weight)))






@click.command()
@click.option('--filename', type=click.File(), default='data/large.csv',
              help="Data not found")
@click.option('--capacity', type=int, default=None,
              help="Maximum weight for the container. By default sets to 80% of the total.")
def main(filename, capacity):

    items, capacity = parse_inputs(filename, capacity)

    qp = build_knapsack_qp(items, capacity)

    print("Submitting QP to solver ")
    
    # solve_on_real_quantum_hardware(items , qp)

    # solve_on_simulator(items , qp)


if __name__ == '__main__':
    main()