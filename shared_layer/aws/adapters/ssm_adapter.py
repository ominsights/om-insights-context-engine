"""
SSM Parameter Store Adapter
===========================

Provides access to AWS SSM Parameter Store for configuration management.
Reusable across all apps in the company.

Usage:
    from shared_layer.aws.adapters.ssm_adapter import SSMAdapter
    
    ssm = SSMAdapter(ssm_client, logger)
    value = ssm.get_parameter("/context-engine/tools/universal")
    params = ssm.get_parameters_by_path("/context-engine/tools/")
"""

import json
from typing import Optional, Dict, Any

from botocore.exceptions import ClientError


class SSMAdapter:
	"""
	AWS SSM Parameter Store adapter.
	
	Features:
	- Get/set individual parameters
	- Get all parameters under a path
	- JSON parsing support
	- Error handling with logging
	"""
	
	def __init__(self, ssm_client, logger=None):
		"""
		Initialize SSM adapter.
		
		Args:
			ssm_client: boto3 SSM client
			logger: Optional logger instance
		"""
		self.ssm_client=ssm_client
		self.logger=logger
	
	def _log(self, level: str, message: str):
		"""Log message if logger is available"""
		if self.logger:
			getattr(self.logger, level, print)(message)
	
	def get_parameter(self, name: str, decrypt: bool = False, default: Optional[str] = None) -> Optional[str]:
		"""
		Get a single parameter value.
		
		Args:
			name: Parameter name (e.g., "/context-engine/tools/universal")
			decrypt: Whether to decrypt SecureString parameters
			default: Default value if parameter not found
		
		Returns:
			Parameter value as string, or default if not found
		"""
		try:
			response=self.ssm_client.get_parameter(Name=name, WithDecryption=decrypt)
			return response["Parameter"]["Value"]
		except ClientError as e:
			if e.response["Error"]["Code"]=="ParameterNotFound":
				self._log("debug", f"SSM parameter not found: {name}")
				return default
			self._log("error", f"SSM get_parameter error: {e}")
			return default
		except Exception as e:
			self._log("error", f"SSM unexpected error: {e}")
			return default
	
	def get_parameter_json(self, name: str, decrypt: bool = False, default: Optional[Any] = None) -> Optional[Any]:
		"""
		Get a parameter and parse as JSON.
		
		Args:
			name: Parameter name
			decrypt: Whether to decrypt SecureString parameters
			default: Default value if parameter not found or invalid JSON
		
		Returns:
			Parsed JSON value, or default
		"""
		value=self.get_parameter(name, decrypt)
		if value is None:
			return default
		
		try:
			return json.loads(value)
		except json.JSONDecodeError as e:
			self._log("error", f"SSM parameter {name} is not valid JSON: {e}")
			return default
	
	def get_parameters_by_path(self, path: str, decrypt: bool = False, recursive: bool = True) -> Dict[str, str]:
		"""
		Get all parameters under a path.
		
		Args:
			path: Parameter path prefix (e.g., "/context-engine/tools/")
			decrypt: Whether to decrypt SecureString parameters
			recursive: Whether to include nested paths
		
		Returns:
			Dict of {parameter_name: value}
		"""
		parameters={}
		
		try:
			paginator=self.ssm_client.get_paginator("get_parameters_by_path")
			
			for page in paginator.paginate(Path=path, WithDecryption=decrypt, Recursive=recursive):
				for param in page.get("Parameters", []):
					# Store with relative path (remove prefix)
					name=param["Name"]
					if name.startswith(path):
						relative_name=name[len(path):].lstrip("/")
					else:
						relative_name=name
					parameters[relative_name]=param["Value"]
			
			self._log("debug", f"SSM fetched {len(parameters)} parameters from {path}")
			return parameters
		
		except ClientError as e:
			self._log("error", f"SSM get_parameters_by_path error: {e}")
			return {}
		except Exception as e:
			self._log("error", f"SSM unexpected error: {e}")
			return {}
	
	def put_parameter(self, name: str, value: str, param_type: str = "String", overwrite: bool = True,
			description: str = "") -> bool:
		"""
		Set a parameter value.
		
		Args:
			name: Parameter name
			value: Parameter value
			param_type: "String", "StringList", or "SecureString"
			overwrite: Whether to overwrite existing parameter
			description: Optional description
		
		Returns:
			True if successful, False otherwise
		"""
		try:
			params={"Name": name, "Value": value, "Type": param_type, "Overwrite": overwrite}
			if description:
				params["Description"]=description
			
			self.ssm_client.put_parameter(**params)
			self._log("info", f"SSM parameter set: {name}")
			return True
		
		except ClientError as e:
			self._log("error", f"SSM put_parameter error: {e}")
			return False
		except Exception as e:
			self._log("error", f"SSM unexpected error: {e}")
			return False
	
	def put_parameter_json(self, name: str, value: Any, overwrite: bool = True, description: str = "") -> bool:
		"""
		Set a parameter value as JSON.
		
		Args:
			name: Parameter name
			value: Value to serialize as JSON
			overwrite: Whether to overwrite existing parameter
			description: Optional description
		
		Returns:
			True if successful, False otherwise
		"""
		try:
			json_value=json.dumps(value)
			return self.put_parameter(name, json_value, "String", overwrite, description)
		except (TypeError, ValueError) as e:
			self._log("error", f"Failed to serialize value to JSON: {e}")
			return False
	
	def delete_parameter(self, name: str) -> bool:
		"""
		Delete a parameter.
		
		Args:
			name: Parameter name
		
		Returns:
			True if successful, False otherwise
		"""
		try:
			self.ssm_client.delete_parameter(Name=name)
			self._log("info", f"SSM parameter deleted: {name}")
			return True
		except ClientError as e:
			if e.response["Error"]["Code"]=="ParameterNotFound":
				self._log("debug", f"SSM parameter not found for deletion: {name}")
				return True  # Already doesn't exist
			self._log("error", f"SSM delete_parameter error: {e}")
			return False
		except Exception as e:
			self._log("error", f"SSM unexpected error: {e}")
			return False