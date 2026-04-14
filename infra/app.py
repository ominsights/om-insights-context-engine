#!/usr/bin/env python3
import os
from aws_cdk import App, Environment
from stacks.context_engine_stack import ContextEngineStack

app = App()

env = Environment(
    account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
    region=os.environ.get("OMINSIGHTS_AWS_REGION", "ap-south-1")
)

ContextEngineStack(app, "OmInsightsContextEngineStack", env=env)

app.synth()
