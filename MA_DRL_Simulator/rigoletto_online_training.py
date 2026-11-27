
"""
decisore delle azioni da intraprendere.
Parte da una random policy, registra le transizioni in csv,
conserva le esperienze in un buffer condiviso e invia a RLCC il batch per il training.
"""

import random
from collections import deque
from rigoletto_online_buffer import RigolettoOnlineNStepBuffer
from rigoletto_rl4cc_client import RigolettoRL4CCClient
from rigoletto_validator import validate_state, validate_action
import json
import math
from pathlib import Path
from datetime import datetime

class RigolettoOnlineTrainer:
    
    def __init__(self, seed=36):
        self.rng = random.Random(seed)
        self.mode = "random" #definiamo la random policy
        self.routing_metrics = None

        # Buffer per la generazione delle esperienze n-step e replay buffer per il campionamento durante il training.
        self.nstep_buffer = RigolettoOnlineNStepBuffer(
            n_step=7, gamma=0.99
        )
        self.replay = deque(maxlen=3000)
        self.nstep_generated = 0
        self.deadline_examples_generated = 0
        self.deadline_examples_sampled = 0

        self.online_training_enabled = False 
        self.client = None
        self.batch_size = 128       #esperienze per batch
        self.train_every = 128
        self.target_update_every = 500
        self.eligible_generated = 0     #numero degli n-step validi
        self.next_training_at = 128     #aggiunta totale di esperienze per il prossimo training
        self.last_target_update_at = 0
        self.max_train_calls = None
        self.on_update_limit = None
        self.train_calls = 0    #numero di training riusciti
        self.checkpoint_every = 100     #frequenza di salvataggio del checkpoint
        self.last_checkpoint_train_calls = None
        self.invalid_dqn_actions = 0
        self.last_training_result = None    #risposta dell'ultimo training

    def get_valid_actions(self, observation):
        """
        Funzione che mi permette di selezionare azioni valide, cioè che corrispondono
        effettivamente a dei satelliti disponibili
        """
        observation = validate_state(observation)
        valid_actions = []

        for action in range(3):
            #individuo le coordinate dei 3 satelliti candidati
            idx = 2 + action * 2
            lat = observation[idx]
            lon = observation[idx + 1]

            if lat < -189.0 and lon < -189.0:
                continue

            valid_actions.append(action)

        return valid_actions



    def select_action(self, observation):
        """
        Seleziona l'azione in funzione alla modalità attiva
        """
        valid_actions = self.get_valid_actions(observation)

        if not valid_actions:
            return None

        #con la mod Random seleziono a caso l'azione da intraprendere
        if self.mode == "random":
            return self.rng.choice(valid_actions)

        #con la mod DQN mi baso sulla policy di RL4CC
        if self.mode == "dqn":
            if self.client is None:
                raise RuntimeError("Client RL4CC non configurato")

            action = self.client.get_action(
                observation,
                explore=self.online_training_enabled
            )
            if action not in valid_actions:
                self.invalid_dqn_actions += 1
                

            return action

        raise ValueError(f"Modalità sconosciuta: {self.mode}")

    def record_transition(
        self, block_id, state, action, reward,
        next_state, terminated, truncated,
        *, fail=False, timeout=False, output_path=None,
        selected_queue_score=None, reward_original=None, queue_penalty=0.0
    ):

        """
        Registra la transizione del DataBlock nel CSV, genera
        le esperienze n-step e aggiorna il replay buffer.
        Se il training online è abilitato, verifica la possibilità
        di effettuare un aggiornamento della rete.
        """

        state = validate_state(state)
        next_state = validate_state(next_state)
        action = validate_action(action)

        if not math.isfinite(float(reward)):
            raise ValueError("Reward non valida")
            
        if timeout:
            finish = "TIMEOUT"
        elif terminated:
            finish = "DONE"
        elif fail:
            finish = "FAIL"
        elif truncated:
            finish = "TRUNCATED"
        else:
            finish = "CONTINUE"

        # Produce esperienze n-step dalle transizioni reali.
        ready = self.nstep_buffer.add(
            block=block_id,
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=terminated,
            truncated=truncated,
            timeout=timeout
        )
        #Inseriamo nel replay solo le esperienze non troncate
        self.replay.extend(
            exp for exp in ready
            if not exp["truncated"]
        )        
        self.nstep_generated += len(ready)
        self.deadline_examples_generated += sum(exp["deadline_timeout"] for exp in ready)
        
        if self.routing_metrics is not None:
            self.routing_metrics.record_transition(
                block=str(block_id),
                action=int(action),
                state=state,
                next_state=next_state,
                reward=float(reward),
                done=int(bool(terminated)),
                fail=int(bool(fail)),
                timeout=int(bool(timeout)),
                truncated=int(bool(truncated)),
                finish=finish,
                selected_queue_score=selected_queue_score,
                reward_original=(
                    float(reward)
                    if reward_original is None
                    else reward_original
                ),
                queue_penalty=queue_penalty
            )

        if self.online_training_enabled:
            self._maybe_train(ready)


    def enable_online_training(
        self,
        *,
        base_url="http://127.0.0.1:8001",
        client=None,
        batch_size=128,
        train_every=128,
        target_update_every=500
    ):
        """
        Configuro RL4CC per il training online
        """
        if self.nstep_generated:
            raise RuntimeError(
                "Attivare il training prima della raccolta dati"
            )

        if min(batch_size, train_every, target_update_every) < 1:
            raise ValueError("Intervalli non validi")

        self.client = (
            client if client is not None
            else RigolettoRL4CCClient(base_url=base_url)
        )
        self.batch_size = batch_size
        self.train_every = train_every
        self.target_update_every = target_update_every
        self.next_training_at = train_every
        self.online_training_enabled = True

    def _maybe_train(self, ready):
        """
        Verifica le condizioni necessarie per il training,
        campiona un batch dal replay buffer e richiede
        l'aggiornamento della DQN a RL4CC.
        """
        # incremento il contatore delle esperienze non troncate
        self.eligible_generated += sum(
            not exp["truncated"] for exp in ready
        )

        if self.max_train_calls is not None and self.train_calls >= self.max_train_calls:
            return

        if self.eligible_generated < self.next_training_at:
            return

        if len(self.replay) < self.batch_size:
            return

        # Estraggo casualmente le esperienze dal replay buffer
        batch = self.rng.sample(list(self.replay), self.batch_size)

        update_target = (
            self.eligible_generated - self.last_target_update_at
            >= self.target_update_every
        )

        result = self.client.train_batch(
            batch,
            gradient_steps=1,
            update_target=update_target
        )

        # Aggiorna i contatori solo dopo una risposta positiva.
        self.train_calls += 1
        self.deadline_examples_sampled += sum(exp["deadline_timeout"] for exp in batch)
        self.last_training_result = result
        self.next_training_at += self.train_every

        if update_target:
            self.last_target_update_at = self.eligible_generated

        #dopo il primo update passo alla mod DQN
        self.mode = "dqn"

        update_limit_reached = self.train_calls == self.max_train_calls
        if self.train_calls % self.checkpoint_every == 0 or update_limit_reached:
            self._save_checkpoint_and_progress()

        if update_limit_reached and self.on_update_limit is not None:
            self.on_update_limit()

    def _save_checkpoint_and_progress(self):
        """
        Salva la DQN e i contatori del training online.
        """

        checkpoint_path = self.client.save_checkpoint()

        """
        etichetta la fase del training per salvarla nel checkpoint:
        fase 1: impara a raggiungere il percorso
        fase 2: ottimizza il percorso, premiando i percorsi più corti
        fase 3: favorisce le decisioni che convergono su Dijkstra

        In caso di alta congestione viene preferito un percorso più "vuoto" a uno più "corto", trattiamo nella rew le code come penalità
        """

        if self.train_calls >= 3900:
            curriculum_phase = 3
        elif self.train_calls >= 750:
            curriculum_phase = 2
        else:
            curriculum_phase = 1

        progress = {
            "saved_at": datetime.now().isoformat(),
            "checkpoint_path": checkpoint_path,
            "train_calls": self.train_calls,
            "eligible_generated": self.eligible_generated,
            "nstep_generated": self.nstep_generated,
            "deadline_examples_generated": self.deadline_examples_generated,
            "deadline_examples_sampled": self.deadline_examples_sampled,
            "next_training_at": self.next_training_at,
            "last_target_update_at": self.last_target_update_at,
            "curriculum_phase": curriculum_phase,
            "mode": self.mode
        }

        output_dir = (
            Path(__file__).resolve().parent
            / "Results"
            / "online_checkpoints"
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        progress_path = (
            output_dir
            / f"progress_{self.train_calls:06d}.json"
        )

        temp_path = progress_path.with_suffix(".tmp")

        temp_path.write_text(
            json.dumps(progress, indent=2),
            encoding="utf-8"
        )

        temp_path.replace(progress_path)
        self.last_checkpoint_train_calls = self.train_calls

        print(
            f"RIGOLETTO CHECKPOINT | "
            f"updates={self.train_calls} | "
            f"fase={curriculum_phase} | "
            f"checkpoint={checkpoint_path}",
            flush=True
        )
    def close(self):
        if self._csv_file is not None:
            self._csv_file.close()
