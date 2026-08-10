import asyncio
import logging
from typing import Dict, Any, List, Optional, Callable, Awaitable
from pydantic import BaseModel, Field
from datetime import datetime, UTC

logger = logging.getLogger("AgentCore")

class Message(BaseModel):
    """Universal message format for inter-agent communication."""
    id: str = Field(default_factory=lambda: str(hash(datetime.now(UTC))))
    run_id: str = Field(default="default_run")
    source: str
    target: str
    payload: Dict[str, Any]
    metadata: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Agent:
    """Base class for all Agents in the Multi-Agent System."""
    def __init__(self, name: str):
        self.name = name
        self.inbox: asyncio.Queue = asyncio.Queue()
        
    async def process(self, message: Message) -> Optional[List[Message]]:
        """
        Process an incoming message and optionally return a list of messages to route.
        Must be implemented by subclasses.
        """
        raise NotImplementedError()


class DAGExecutor:
    """
    Bespoke asynchronous executor for routing messages between Agents based on a DAG.
    Ensures scientific transparency and full control over state without relying on opaque frameworks.
    """
    def __init__(self):
        self.agents: Dict[str, Agent] = {}
        self.edges: Dict[str, List[str]] = {}
        self._running = False
        
    def register_agent(self, agent: Agent):
        self.agents[agent.name] = agent
        if agent.name not in self.edges:
            self.edges[agent.name] = []
            
    def add_edge(self, source_name: str, target_name: str):
        if source_name not in self.agents or target_name not in self.agents:
            raise ValueError("Agents must be registered before adding edges.")
        self.edges[source_name].append(target_name)
        
    async def _agent_worker(self, agent: Agent, output_queue: asyncio.Queue):
        while self._running:
            try:
                message = await agent.inbox.get()
                logger.debug(f"Agent {agent.name} processing message from {message.source}")
                
                # Execute agent logic
                out_messages = await agent.process(message)
                
                # Route outputs to targets based on DAG edges
                if out_messages:
                    for out_msg in out_messages:
                        out_msg.source = agent.name
                        # If the agent specified a target, respect it. Otherwise, broadcast to DAG children.
                        if out_msg.target and out_msg.target in self.agents:
                            await output_queue.put(out_msg)
                        else:
                            for child in self.edges[agent.name]:
                                child_msg = out_msg.model_copy()
                                child_msg.target = child
                                await output_queue.put(child_msg)
                                
                agent.inbox.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in agent {agent.name}: {e}", exc_info=True)

    async def _router_worker(self, output_queue: asyncio.Queue):
        while self._running:
            try:
                message = await output_queue.get()
                if message.target in self.agents:
                    await self.agents[message.target].inbox.put(message)
                else:
                    logger.warning(f"Message dropped: Target '{message.target}' not found.")
                output_queue.task_done()
            except asyncio.CancelledError:
                break
                
    async def execute(self, initial_messages: List[Message]):
        self._running = True
        output_queue = asyncio.Queue()
        
        # Start router
        router_task = asyncio.create_task(self._router_worker(output_queue))
        
        # Start agents
        agent_tasks = []
        for agent in self.agents.values():
            task = asyncio.create_task(self._agent_worker(agent, output_queue))
            agent_tasks.append(task)
            
        # Seed the network
        for msg in initial_messages:
            if msg.target in self.agents:
                await self.agents[msg.target].inbox.put(msg)
                
        # Wait for all agent inboxes to drain
        for agent in self.agents.values():
            await agent.inbox.join()
            
        # Wait for router to drain
        await output_queue.join()
        
        self._running = False
        router_task.cancel()
        for task in agent_tasks:
            task.cancel()
            
        await asyncio.gather(router_task, *agent_tasks, return_exceptions=True)
        logger.info("DAG Execution completed.")
