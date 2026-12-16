import sys
import os

# Add both paths so imports work
sys.path.insert(0, r'C:\Users\User\hermes-superbrain-work\plugins')
sys.path.insert(0, r'C:\Users\User/hermes-superbrain-work')

from load_balancer import LoadBalancerEngine
import json

print('Import successful')
print('Name:', LoadBalancerEngine.name)

engine = LoadBalancerEngine()

# Test 1: Simple local route
result = engine.handle_tool_call('route_request', {
    'prompt': 'What is 2+2?',
    'task_type': 'simple',
    'split': 'cloud_90_local_10'
})
print('Test 1 - Simple local route:')
result_data = json.loads(result)
print(f'  Source: {result_data.get("source")}')
print(f'Content: {result_data.get("content", "")[:100]}')
print()

# Test 2: Reasoning (cloud)
result = engine.handle_tool_call('route_request', {
    'prompt': 'Design a distributed consensus protocol',
    'task_type': 'reasoning',
    'split': 'cloud_90_local_10'
})
print('Test 2 - Reasoning (cloud):')
result_data = json.loads(result)
print(f'  Source: {result_data.get("source")}')
print(f'Content: {result_data.get("content", "")[:100]}')
print()

# Test 3: Consensus
result = engine.handle_tool_call('route_request', {
    'prompt': 'What is 2+2?',
    'task_type': 'simple',
    'split': 'cloud_90_local_10',
    'require_consensus': True
})
print('Test 3 - Consensus:')
result_data = json.loads(result)
print(f'  Source: {result_data.get("source")}')
print(f'Content: {result_data.get("content", "")[:100]}')
print()

# Test 4: Stats
result = engine.get_stats()
print(f'Test 4 - Stats: {result}')