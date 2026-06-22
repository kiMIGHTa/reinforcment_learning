import numpy as np
import gymnasium

class RLModel:
    def __init__(self):
        #learning rate --> how big is the lesson (too high-model overreacts/too low - model learns slow)
        self.learning_rate= 0.8

        #gamma --> how much the AI cares about future rewards vs rn (high gamma means it thinks about the goal several steps ahead)
        self.gamma = 0.95

        #epsilon (curiosity dial ) --> chance it'll do something random instead of what it knows
        self.epsilon = 1.0 #(1.0-->100% random)
        #epsilon decay --> shrinking the curiosity dial (turning exploration to exploitation i.e the AI uses the )
        self.epsilon_decay = 0.995
        #epsilon_min --> bottom curiosisty value. this is so it never stops exploring
        self.epsilon_min = 0.01

        self.episodes = 5000
        #sets up the AI's brain
        self.env, self.n_states, self.n_actions = self.setup_env()

        self.q_table = np.zeros((self.n_states, self.n_actions))


    # the AI's "brain space" --> where it lives
    def setup_env(self, is_slippery=False):
        self.env = gymnasium.make(
            'FrozenLake-v1',
            desc=None,
            map_name='4x4',
            is_slippery = is_slippery
        )
        return self.env, self.env.observation_space.n, self.env.action_space.n
    

    def choose_action(self, state):
        """
        decision function --> the model decides between exploiting the knowledge it has or exploring.
        """
        random_n = np.random.random()

        # Exploration
        #if random number is below epsilon it makes a completely random move
        if random_n < self.epsilon:
            return self.env.action_space.sample()
        
        # Exploitation
        # otherwise use brain table of the current square and picks the move with the highest number
        return np.argmax(self.q_table[state])

    def update_qtable(self, state, action, reward, next_state, done):
        """ 
        the learning function --> the model calculates the best move 
        i.e reward it just got + gamma * best future value (unless terminal)
        """
        q_current = self.q_table[state, action]

        # For terminal states the target is just the immediate reward
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])

        # nudges the old guess towards the target --> the gap btwn what it expected and what actually happened(i.e the error) shrinks 
        self.q_table[state, action] = q_current + self.learning_rate * (target - q_current)
        # the squares closer to the goal will have higher values and the ones further away will have lower values. over time the AI learns which moves are better in each square
    def train(self):
        count = 0
        for episode in range(self.episodes):
            state, _ = self.env.reset()
            done = False

            while not done:
                # the AI decides what to do based on its current knowledge and a bit of randomness
                action = self.choose_action(state)
                next_state, reward, terminate, truncated, _= self.env.step(action)
                if reward == 1.0:
                    count += 1
                self.update_qtable(state, action, reward, next_state, done)
                state = next_state
                # gets to the goal or falls into a hole,
                done = terminate or truncated

            # Decay epsilon after each episode(per game)
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
            
            if self.epsilon < self.epsilon_min:
                self.epsilon = self.epsilon_min
            
            if episode % 200 == 0:
                print(f"Episode: {episode}, Epsilon: {self.epsilon:.4f} && Win rate: {(count/(episode-1))*100}%")

if __name__ == "__main__":
    model = RLModel()
    model.train()