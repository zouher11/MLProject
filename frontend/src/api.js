export async function api(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error('Connexion au serveur local interrompue. Relancez l’analyse lorsque la connexion est rétablie.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'Le serveur n’a pas pu terminer cette requête.');
  }
  if (data === null) throw new Error('La réponse du serveur est illisible.');
  return data;
}
