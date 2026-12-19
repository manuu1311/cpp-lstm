@tool
extends EditorScript

func _init() -> void:
	var agent := LSTMPolicy.new()
	agent.load_weights("res://src/racing_agent.bin")
	agent.reset_state()

	var obs := PackedFloat32Array()
	obs.resize(384)

	for i in range(obs.size()):
		obs[i] = 0.5

	var iterations := 25

	# Warm-up
	for i in range(10):
		agent.act_continuous(obs)

	var start := Time.get_ticks_usec()

	for i in range(iterations):
		agent.act_continuous(obs)

	var elapsed := Time.get_ticks_usec() - start

	print("Average: ", elapsed / float(iterations)/1000, " ms")
	print("Total: ", elapsed / 1000.0, " ms")

	print("Execution time: ", elapsed / 1000.0, " ms")
	print(agent.act_continuous(obs),agent.act_from_obs(obs),agent.sample_from_obs(obs))
